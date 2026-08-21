"""
takapy_code/providers/anthropic_provider.py

設計の要点:
  - 認証/HTTP/リトライは公式 SDK (`anthropic`) に任せる
  - Anthropic は messages 配列内に system を含められないので
    system パラメータとして独立に渡す
  - ツール結果は user ロール + tool_result ブロックとして返す必要がある
  - stop_reason ('end_turn' / 'tool_use' / 'max_tokens' …) を
    takapy-code の統一 FinishReason 型にマッピングする
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from ..types import (
    FinishReason,
    GenerateParams,
    GenerateTextResult,
    LanguageModel,
    LLMApiError,
    Message,
    Provider,
    ToolCall,
    Usage,
)


# ---------------------------------------------------------------------------
# takapy-code Message[] → Anthropic messages.create() の入力形式へ変換
# ---------------------------------------------------------------------------


def _convert_messages(messages: List[Message]) -> List[Dict[str, Any]]:
    """system 以外のメッセージを Anthropic 形式に変換する。

    - tool ロール → user ロール + tool_result ブロック
    - assistant ロール + tool_calls → assistant ロール + tool_use ブロック
    - その他 → role + content string
    """
    converted: List[Dict[str, Any]] = []
    for m in messages:
        if m.role == "system":
            # system は独立した引数として渡すので除外
            continue
        if m.role == "tool":
            # ツールの結果は user ロール + tool_result ブロックで送信する
            converted.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": m.tool_call_id,
                            "content": m.content,
                        }
                    ],
                }
            )
            continue
        if m.role == "assistant" and m.tool_calls:
            # assistant の応答にツール呼び出しが含まれる場合
            content: List[Dict[str, Any]] = []
            if m.content:
                content.append({"type": "text", "text": m.content})
            for tc in m.tool_calls:
                content.append(
                    {
                        "type": "tool_use",
                        "id": tc.tool_call_id,
                        "name": tc.name,
                        "input": tc.args,
                    }
                )
            converted.append({"role": "assistant", "content": content})
            continue
        # 通常の user / assistant メッセージ
        role = "assistant" if m.role == "assistant" else "user"
        converted.append({"role": role, "content": m.content})
    return converted


# ---------------------------------------------------------------------------
# stop_reason → FinishReason の統一マッピング
# ---------------------------------------------------------------------------


def _map_finish_reason(stop_reason: Optional[str]) -> FinishReason:
    """Anthropic の stop_reason を統一 FinishReason 型に変換。"""
    if stop_reason == "end_turn":
        return "stop"
    if stop_reason == "tool_use":
        return "tool_calls"
    if stop_reason == "max_tokens":
        return "length"
    return "stop"


# ---------------------------------------------------------------------------
# Factory 関数: create_anthropic(config) → Provider
# ---------------------------------------------------------------------------


def create_anthropic(
    api_key: Optional[str] = None,
    max_retries: Optional[int] = None,
) -> Provider:
    """Anthropic プロバイダーを生成する Factory 関数。

    使い方::

        anthropic = create_anthropic()                    # 環境変数を使う
        model = anthropic("claude-sonnet-4-5-20250109")    # LanguageModel を返す
        result = await generate_text(model=model, messages=[...])
    """

    # 公式 SDK は import 時にライブラリが未インストールでもエラーにせず、
    # 実際に使うタイミングで遅延 import する (CI でテストしやすくするため)。
    try:
        from anthropic import AsyncAnthropic, APIError  # type: ignore
    except ImportError as exc:  # pragma: no cover - 依存無しでの安全側
        raise RuntimeError(
            "anthropic SDK がインストールされていません。 "
            "`pip install anthropic` を実行してください。"
        ) from exc

    client = AsyncAnthropic(
        # 省略時は環境変数 ANTHROPIC_API_KEY を自動参照
        api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
        # takapy-code-core 側でリトライを制御するため、SDK 側はデフォルト 0
        max_retries=0 if max_retries is None else max_retries,
    )

    def _provider(model_id: str) -> LanguageModel:
        class _AnthropicModel:
            async def do_generate(
                self, params: GenerateParams
            ) -> GenerateTextResult:
                # system メッセージを分離して system パラメータに渡す
                system_messages = [
                    m.content for m in params.messages if m.role == "system"
                ]
                system_text = "\n".join(system_messages) if system_messages else None

                # ツール定義を Anthropic 形式に変換
                anthropic_tools = (
                    [
                        {
                            "name": t.name,
                            "description": t.description,
                            "input_schema": t.parameters,
                        }
                        for t in params.tools
                    ]
                    if params.tools
                    else None
                )

                try:
                    kwargs: Dict[str, Any] = dict(
                        model=model_id,
                        messages=_convert_messages(params.messages),
                        max_tokens=params.max_tokens or 4096,
                    )
                    if system_text:
                        kwargs["system"] = system_text
                    if params.temperature is not None:
                        kwargs["temperature"] = params.temperature
                    if anthropic_tools:
                        kwargs["tools"] = anthropic_tools

                    response = await client.messages.create(**kwargs)
                except APIError as error:  # type: ignore
                    # SDK 例外を LLMApiError に統一: 統一された
                    # エラー型でツール呼び出し側を簡素化する
                    raise LLMApiError(
                        status=getattr(error, "status_code", 500) or 500,
                        provider="anthropic",
                        code=getattr(error, "type", None),
                        message=str(error),
                        raw=error,
                    ) from error

                # レスポンスからテキストとツール呼び出しを抽出
                text_blocks = [
                    b for b in response.content if getattr(b, "type", "") == "text"
                ]
                text = "".join(getattr(b, "text", "") for b in text_blocks)

                tool_use_blocks = [
                    b for b in response.content if getattr(b, "type", "") == "tool_use"
                ]
                tool_calls: Optional[List[ToolCall]] = None
                if tool_use_blocks:
                    tool_calls = [
                        ToolCall(
                            tool_call_id=b.id,
                            name=b.name,
                            args=dict(b.input or {}),
                        )
                        for b in tool_use_blocks
                    ]

                usage = Usage(
                    prompt_tokens=getattr(response.usage, "input_tokens", None)
                    if response.usage
                    else None,
                    completion_tokens=getattr(response.usage, "output_tokens", None)
                    if response.usage
                    else None,
                    total_tokens=(
                        (response.usage.input_tokens or 0)
                        + (response.usage.output_tokens or 0)
                        if response.usage
                        else None
                    ),
                )

                return GenerateTextResult(
                    text=text,
                    finish_reason=_map_finish_reason(response.stop_reason),
                    tool_calls=tool_calls,
                    usage=usage,
                )

        return _AnthropicModel()

    return _provider
