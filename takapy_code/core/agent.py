"""
takapy_code/core/agent.py — Agent クラス。

思考ループ + ツール実行 + 承認ポリシー + 無限ループ防止 +
エラーハンドリングを 1 つのクラスにまとめた、再利用可能な
コーディングエージェントの中核。

ステップ:
  1. 会話ループ開始
  2. ツール実行
  3. 承認チェック
  4. 制限チェック (max_steps)
"""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence

from ..types import (
    GenerateTextResult,
    LanguageModel,
    Message,
    Tool,
    ToolCall,
)
from .approval import request_approval
from .generate_text import generate_text


ApprovalFn = Callable[[str, Dict[str, Any]], Awaitable[bool]]


# ---------------------------------------------------------------------------
# AgentConfig — Agent クラスの設定
# ---------------------------------------------------------------------------


@dataclass
class AgentConfig:
    """Agent クラスのコンストラクタに渡す設定。

    name        : ログ出力用のエージェント名
    instructions: システムプロンプト
    model       : LanguageModel (Provider("model-id") で取得したもの)
    tools       : 利用可能なツール (object か list を渡す。dict の場合は
                  values() を取り出して配列化する)
    max_steps   : 最大ステップ数 (デフォルト 10)
    verbose     : True にすると詳細ログを出力する (デフォルト False)
    approval_func: 承認関数。CI/CD では always_approve を渡す
    """

    name: str
    instructions: str
    model: LanguageModel
    tools: Sequence[Tool]
    max_steps: int = 10
    verbose: bool = False
    approval_func: Optional[ApprovalFn] = None


# ---------------------------------------------------------------------------
# execute_tool — エラーを文字列として返すラッパー
# ---------------------------------------------------------------------------


async def execute_tool(tool: Tool, args: Dict[str, Any]) -> str:
    """ツールを実行し、例外が起きてもスローせずエラー文字列を返す。

    LLM はエラーメッセージを見て代替手段を判断したり、別ツールを
    試すなど自律的な回復ができる。
    """
    try:
        return await tool.execute(args)
    except Exception as error:
        return f"エラー: {error}"


# ---------------------------------------------------------------------------
# Agent クラス
# ---------------------------------------------------------------------------


class Agent:
    """思考ループを司るコーディングエージェント本体。

    使い方::

        agent = Agent(AgentConfig(
            name="takapy-code",
            instructions="あなたはコーディングエージェントです。",
            model=anthropic("claude-sonnet-4-5-20250109"),
            tools=[read_file, write_file, edit_file, exec_command],
            max_steps=20,
            verbose=True,
        ))
        result = await agent.generate("calculator.ts にテストを追加して")
    """

    def __init__(self, config: AgentConfig) -> None:
        self.name = config.name
        self.instructions = config.instructions
        self.model = config.model
        self.tools: List[Tool] = list(config.tools)
        self.max_steps = config.max_steps
        self.verbose = config.verbose
        # approval_func が指定されなければ対話プロンプトを使用
        self.approval_func: ApprovalFn = (
            config.approval_func or request_approval
        )

    # -- private helpers ----------------------------------------------------

    def _log(self, message: str) -> None:
        if self.verbose:
            sys.stdout.write(message + "\n")
            sys.stdout.flush()

    # -- public API ---------------------------------------------------------

    async def generate(self, user_prompt: str) -> Dict[str, Any]:
        """思考ループの本体。

        ステップ 1: 会話ループの開始
        ステップ 2: ツール実行
        ステップ 3: 承認チェック
        ステップ 4: 制限チェック (max_steps)
        """
        messages: List[Message] = [
            Message(role="system", content=self.instructions),
            Message(role="user", content=user_prompt),
        ]

        current_step = 0
        final_text = ""
        tool_call_count = 0

        # while ループで maxSteps まで処理を繰り返す
        while current_step < self.max_steps:
            current_step += 1
            if self.verbose:
                self._log(
                    f"\n=== ステップ {current_step}/{self.max_steps} ==="
                )

            response: GenerateTextResult = await generate_text(
                model=self.model,
                messages=messages,
                tools=self.tools,
            )

            # テキスト応答を保存
            if response.text:
                final_text = response.text
                self._log(f"[応答] {response.text}")

            # ステップ 2: ツール実行
            if response.tool_calls:
                messages.append(
                    Message(
                        role="assistant",
                        content=response.text,
                        tool_calls=response.tool_calls,
                    )
                )

                for tool_call in response.tool_calls:
                    tool = next(
                        (t for t in self.tools if t.name == tool_call.name),
                        None,
                    )
                    if tool is None:
                        # ツールが見つからない場合
                        messages.append(
                            Message(
                                role="tool",
                                tool_call_id=tool_call.tool_call_id,
                                name=tool_call.name,
                                content=(
                                    f"エラー: ツール {tool_call.name!r} が "
                                    "見つかりません"
                                ),
                            )
                        )
                        continue

                    if self.verbose:
                        self._log(
                            f"[ツール実行] {tool_call.name}"
                            f"({json.dumps(tool_call.args, ensure_ascii=False)})"
                        )

                    # ステップ 3: 承認チェック
                    if tool.needs_approval:
                        approved = await self.approval_func(
                            tool_call.name, tool_call.args
                        )
                        if not approved:
                            messages.append(
                                Message(
                                    role="tool",
                                    tool_call_id=tool_call.tool_call_id,
                                    name=tool_call.name,
                                    content=(
                                        "ユーザーによってキャンセルされました。 "
                                        "別の方法を検討してください。"
                                    ),
                                )
                            )
                            continue

                    # ツールを実行 (execute_tool 関数を使用)
                    result = await execute_tool(tool, tool_call.args)
                    tool_call_count += 1

                    if self.verbose:
                        truncated = (
                            result[:200] + ("..." if len(result) > 200 else "")
                        )
                        self._log(f"[結果] {truncated}")

                    messages.append(
                        Message(
                            role="tool",
                            tool_call_id=tool_call.tool_call_id,
                            name=tool_call.name,
                            content=result,
                        )
                    )

                # ツールを呼んだ場合は次のループへ
                continue

            # ツール呼び出しがない場合は完了 (会話履歴に追加して終了)
            messages.append(
                Message(role="assistant", content=response.text)
            )
            break

        # ループ終了後のチェック
        if current_step >= self.max_steps:
            sys.stderr.write("警告: 最大ステップ数に達しました\n")

        # ツール未使用で終了した場合の警告
        if tool_call_count == 0 and current_step == 1:
            sys.stderr.write(
                "警告: ツールが一度も使用されずに終了しました\n"
            )

        return {"text": final_text, "messages": messages, "steps": current_step}
