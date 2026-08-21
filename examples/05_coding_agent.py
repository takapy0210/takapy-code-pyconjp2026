"""
examples/05_coding_agent.py — while ループだけで作る最小のコーディングエージェント

最小のコーディングエージェントを Agent クラスを使わずに while ループだけで
構築する例 (Agent クラスの実装前の説明用)。
"""

from __future__ import annotations

import asyncio
import json

from takapy_code import Message, generate_text
from takapy_code.providers import create_anthropic
from takapy_code.tools import all_tools, set_workspace_root


async def main() -> None:
    set_workspace_root("workspace")

    provider = create_anthropic()
    model = provider("claude-sonnet-4-5-20250109")

    messages = [
        Message(
            role="system",
            content="あなたはファイル操作ができるアシスタントです。",
        ),
        Message(role="user", content="README.md の内容を教えて"),
    ]

    final_text = ""
    while True:
        response = await generate_text(
            model=model, messages=messages, tools=all_tools
        )
        if response.text:
            final_text = response.text
            print(response.text)

        # ツール呼び出しがあれば assistant メッセージ追加
        if response.tool_calls and len(response.tool_calls) > 0:
            messages.append(
                Message(
                    role="assistant",
                    content=response.text,
                    tool_calls=response.tool_calls,
                )
            )
            for tool_call in response.tool_calls:
                print(f"[ツール実行] {tool_call.name}")
                tool = next(
                    (t for t in all_tools if t.name == tool_call.name), None
                )
                if tool is None:
                    raise RuntimeError(f"Unknown tool: {tool_call.name}")
                result = await tool.execute(tool_call.args)
                messages.append(
                    Message(
                        role="tool",
                        tool_call_id=tool_call.tool_call_id,
                        name=tool_call.name,
                        content=result,
                    )
                )
            continue

        messages.append(Message(role="assistant", content=response.text))

        if response.finish_reason == "stop":
            break

    print("\n--- 最終応答 ---")
    print(final_text)


if __name__ == "__main__":
    asyncio.run(main())
