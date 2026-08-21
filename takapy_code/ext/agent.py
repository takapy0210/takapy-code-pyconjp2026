"""takapy_code/ext/agent.py — ExtAgent (進化した思考ループ)。

コアの Agent.generate() は一枚岩でフックポイントが無い。コアを最小実装の
まま保つ方針のため、ExtAgent はループ本体を意図的に複製し、以下を注入する:

  1. messages 引数 — 前ターンの会話履歴を引き継ぐ (REPL)
  2. (Stage 2) ステップ冒頭の圧縮チェック
  3. generate_text の代わりに stream_generate (on_text コールバック)
  4. (Stage 3) 連続 task 呼び出しの並列実行 / (Stage 5) フック
"""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ..core.agent import Agent, AgentConfig, execute_tool
from ..types import GenerateTextResult, Message, Tool, Usage
from .compaction import CompactionConfig, compact, should_compact
from .hooks import HookDecision, PostToolHook, PreToolHook
from .permissions import denial_message, make_approval_func
from .streaming import stream_generate


def _group_tool_calls(tool_calls):
    """連続する task 呼び出しをまとめ、それ以外は 1 件ずつのグループにする。

    例: [task, task, readFile, task] → [[task, task], [readFile], [task]]
    """
    groups: List[List[Any]] = []
    for tc in tool_calls:
        if tc.name == "task" and groups and groups[-1][-1].name == "task":
            groups[-1].append(tc)
        else:
            groups.append([tc])
    return groups


@dataclass
class ExtAgentConfig(AgentConfig):
    """ExtAgent の設定 (最終形 — 設計書 4.1 節)。"""

    permission_mode: str = "default"  # "default" | "plan" | "yolo"
    compaction: Optional[CompactionConfig] = None
    pre_tool_hooks: List[PreToolHook] = field(default_factory=list)
    post_tool_hooks: List[PostToolHook] = field(default_factory=list)


class ExtAgent(Agent):
    """思考ループを複製した進化版エージェント。"""

    def __init__(self, config: ExtAgentConfig) -> None:
        super().__init__(config)
        self.permission_mode = config.permission_mode
        self.compaction = config.compaction
        self.pre_tool_hooks = list(config.pre_tool_hooks)
        self.post_tool_hooks = list(config.post_tool_hooks)
        # approval_func 未指定なら permission_mode から導出する。
        # (コアの __init__ は未指定時 request_approval を入れるため、
        #  config.approval_func is None で判定して上書きする)
        if config.approval_func is None:
            self.approval_func = make_approval_func(config.permission_mode)

    async def generate(
        self,
        user_prompt: str,
        *,
        messages: Optional[List[Message]] = None,
        on_text: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        if messages is None:
            messages = [Message(role="system", content=self.instructions)]
        else:
            messages = list(messages)  # 呼び出し元のリストを破壊しない
        messages.append(Message(role="user", content=user_prompt))

        current_step = 0
        final_text = ""
        last_usage: Optional[Usage] = None

        while current_step < self.max_steps:
            current_step += 1
            self._log(f"\n=== ステップ {current_step}/{self.max_steps} ===")

            # ステップ冒頭の圧縮チェック (拡張ポイント 2)
            if self.compaction and should_compact(
                last_usage, messages, self.compaction
            ):
                before = len(messages)
                messages = await compact(self.model, messages, self.compaction)
                self._log(
                    f"[圧縮] メッセージ数 {before} → {len(messages)}"
                )

            response: GenerateTextResult = await stream_generate(
                self.model, messages, tools=self.tools, on_text=on_text
            )
            if response.usage:
                last_usage = response.usage

            if response.text:
                final_text = response.text

            if response.tool_calls:
                messages.append(
                    Message(
                        role="assistant",
                        content=response.text,
                        tool_calls=response.tool_calls,
                    )
                )
                # 連続する task 呼び出しのグループだけ並列 (fan-out) 実行する
                for group in _group_tool_calls(response.tool_calls):
                    if len(group) > 1:
                        results = await asyncio.gather(
                            *(self._run_tool_call(tc) for tc in group)
                        )
                    else:
                        results = [await self._run_tool_call(group[0])]
                    for tc, result in zip(group, results):
                        messages.append(
                            Message(
                                role="tool",
                                tool_call_id=tc.tool_call_id,
                                name=tc.name,
                                content=result,
                            )
                        )
                continue

            messages.append(Message(role="assistant", content=response.text))
            break

        if current_step >= self.max_steps:
            sys.stderr.write("警告: 最大ステップ数に達しました\n")

        return {
            "text": final_text,
            "messages": messages,
            "steps": current_step,
            "usage": last_usage,
        }

    async def _run_tool_call(self, tool_call) -> str:
        """1 つのツール呼び出しを (承認 → 実行) して結果文字列を返す。"""
        tool = next((t for t in self.tools if t.name == tool_call.name), None)
        if tool is None:
            return f"エラー: ツール {tool_call.name!r} が見つかりません"

        if self.verbose:
            self._log(
                f"[ツール実行] {tool_call.name}"
                f"({json.dumps(tool_call.args, ensure_ascii=False)})"
            )

        # 一層目: pre フック (yolo でも必ず通る機械的安全装置)
        for hook in self.pre_tool_hooks:
            try:
                decision = await hook(tool_call.name, tool_call.args)
            except Exception as exc:
                # fail-closed: 安全装置は壊れたら閉じる
                return f"エラー: フックが失敗したため実行を拒否しました ({exc})"
            if not decision.allow:
                return decision.reason or "フックによって拒否されました"

        # 二層目: 承認 (人間の判断 / permission_mode 由来)
        if tool.needs_approval:
            approved = await self.approval_func(tool_call.name, tool_call.args)
            if not approved:
                return denial_message(self.permission_mode)

        result = await execute_tool(tool, tool_call.args)

        # post フック (監査ログ)。失敗しても結果は返す
        for hook in self.post_tool_hooks:
            try:
                await hook(tool_call.name, tool_call.args, result)
            except Exception as exc:
                sys.stderr.write(f"警告: post フックが失敗しました ({exc})\n")

        return result
