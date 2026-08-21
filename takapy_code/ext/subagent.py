"""takapy_code/ext/subagent.py — task ツール (サブエージェント)。

task ツールの中身は「新品の ExtAgent」。独立した会話履歴で走らせ、
最終テキストだけを親に返す (コンテキスト分離)。サブエージェントには
task ツールを渡さないため、再帰は構造的に深さ 1 で止まる。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..core.approval import always_approve
from ..tools import read_file
from ..types import LanguageModel, Tool

MAX_RESULT_CHARS = 4000

_SUB_INSTRUCTIONS = (
    "あなたは親エージェントから調査タスクを委譲されたサブエージェント"
    "です。与えられたタスクを遂行し、親に返すべき要点だけを簡潔に"
    "報告してください。"
)


def create_task_tool(
    model: LanguageModel,
    tools: Optional[List[Tool]] = None,
    *,
    max_steps: int = 8,
) -> Tool:
    """task ツールを生成する。

    デフォルトのサブツールは readFile のみ (読み取り専用) なので
    needs_approval=False にでき、親の承認フローを汚さない。
    """
    sub_tools: List[Tool] = list(tools) if tools is not None else [read_file]

    async def _execute(args: Dict[str, Any]) -> str:
        prompt = args.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt は必須です (string)")

        # 循環 import 回避のため関数内 import (agent.py が subagent の
        # 並列実行を知る必要はないが、将来の相互参照に備える)
        from .agent import ExtAgent, ExtAgentConfig

        sub = ExtAgent(
            ExtAgentConfig(
                name="subagent",
                instructions=_SUB_INSTRUCTIONS,
                model=model,
                tools=sub_tools,
                max_steps=max_steps,
                approval_func=always_approve,
            )
        )
        result = await sub.generate(prompt)
        text = result["text"] or "(サブエージェントは応答を返しませんでした)"
        if result["steps"] >= max_steps:
            text += "\n[注意: max_steps に達したため調査は打ち切られました]"
        return text[:MAX_RESULT_CHARS]

    return Tool(
        name="task",
        description=(
            "調査タスクをサブエージェントに委譲する。サブエージェントは"
            "独立した会話でタスクを遂行し、最終レポートだけを返す。"
            "複数の独立した調査は task を並列に呼び出すと速い。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "description": "タスクの短い説明 (ログ表示用)",
                },
                "prompt": {
                    "type": "string",
                    "description": "サブエージェントへの具体的な指示",
                },
            },
            "required": ["prompt"],
        },
        execute=_execute,
        needs_approval=False,
    )
