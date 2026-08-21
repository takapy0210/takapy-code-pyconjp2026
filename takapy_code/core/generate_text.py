"""
takapy_code/core/generate_text.py — 統一エントリポイント。

設計のポイント:
  - プロバイダーを切り替えても呼び出し方は同じ
  - 会話履歴管理は takapy-code 側に残す
  - 仕様は provider.do_generate に押し付ける
  - generate_text は統一インタフェースを保証する
"""

from __future__ import annotations

import asyncio
from typing import List, Optional

from ..types import (
    GenerateParams,
    GenerateTextResult,
    LanguageModel,
    Message,
    Tool,
)


async def generate_text(
    model: LanguageModel,
    messages: List[Message],
    tools: Optional[List[Tool]] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    cancel_event: Optional[asyncio.Event] = None,
) -> GenerateTextResult:
    """LanguageModel に対する統一インタフェース。

    引数として受け取った model の do_generate メソッドを呼び出すだけの
    シンプルな関数。複雑なロジック (SDK 呼び出し、エラー処理、
    レスポンス変換) はすべてプロバイダー層に隠蔽されている。
    """
    params = GenerateParams(
        messages=messages,
        tools=tools,
        temperature=temperature,
        max_tokens=max_tokens,
        cancel_event=cancel_event,
    )
    return await model.do_generate(params)
