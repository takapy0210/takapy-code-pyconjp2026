"""
examples/03_multi_provider.py — マルチプロバイダー対応のテスト

3 つのプロバイダーすべてに対して同じ「AIエージェントとは何ですか？」
というプロンプトを投げて応答を比較する。

実行::

    $ export ANTHROPIC_API_KEY=...
    $ export OPENAI_API_KEY=...
    $ export GEMINI_API_KEY=...
    $ python examples/03_multi_provider.py
"""

from __future__ import annotations

import asyncio

from takapy_code import Message, generate_text
from takapy_code.providers import create_anthropic, create_openai, create_google


async def main() -> None:
    messages = [
        Message(role="user", content="AIエージェントとは何ですか?"),
    ]

    # OpenAI
    openai_provider = create_openai()
    result1 = await generate_text(
        model=openai_provider("gpt-5-mini"), messages=messages
    )
    print("[OpenAI]:", result1.text)

    # Anthropic
    anthropic_provider = create_anthropic()
    result2 = await generate_text(
        model=anthropic_provider("claude-sonnet-4-5-20250109"),
        messages=messages,
    )
    print("[Anthropic]:", result2.text)

    # Google
    google_provider = create_google()
    result3 = await generate_text(
        model=google_provider("gemini-2.5-flash"),
        messages=messages,
    )
    print("[Google]:", result3.text)


if __name__ == "__main__":
    asyncio.run(main())
