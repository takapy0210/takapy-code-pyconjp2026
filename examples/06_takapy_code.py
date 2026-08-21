"""
examples/06_takapy_code.py — takapy-code を組み立てる

Agent クラスを使った最終的なコーディングエージェントの実行例。
"""

from __future__ import annotations

import asyncio

from takapy_code import Agent, AgentConfig
from takapy_code.core.approval import always_approve
from takapy_code.providers import create_anthropic
from takapy_code.tools import all_tools, set_workspace_root


async def main() -> None:
    set_workspace_root("workspace")

    provider = create_anthropic()
    model = provider("claude-sonnet-4-5-20250109")

    coding_agent = Agent(
        AgentConfig(
            name="takapy-code",
            instructions=(
                "あなたはコーディングエージェントです。 "
                "慎重に作業してください。"
            ),
            model=model,
            tools=all_tools,
            max_steps=20,
            verbose=True,
            # 対話なしで自動承認したい場合はこちら
            # approval_func=always_approve,
        )
    )

    result = await coding_agent.generate(
        "tests/example.test.ts のテストを修正して"
    )
    print("\n--- 最終結果 ---")
    print(result["text"])
    print(f"ステップ数: {result['steps']}")


if __name__ == "__main__":
    asyncio.run(main())
