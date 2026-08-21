"""takapy_code/ext/streaming.py — ストリーミング対応の統一エントリ。

コアの generate_text() と同じ役割だが、モデルが do_stream を持って
いれば逐次テキストを on_text コールバックに流す。持っていなければ
do_generate にフォールバックし、全文を一括で on_text に渡す
(ダックタイピングによる後方互換)。
"""

from __future__ import annotations

from typing import Callable, List, Optional, Protocol

from ..types import (
    GenerateParams,
    GenerateTextResult,
    LanguageModel,
    Message,
    Tool,
)

OnText = Callable[[str], None]


class StreamingModel(Protocol):
    """LanguageModel + do_stream。ストリーミング可能なモデルの型。"""

    async def do_generate(self, params: GenerateParams) -> GenerateTextResult:
        ...

    async def do_stream(
        self, params: GenerateParams, on_text: OnText
    ) -> GenerateTextResult:
        ...


async def stream_generate(
    model: LanguageModel,
    messages: List[Message],
    tools: Optional[List[Tool]] = None,
    on_text: Optional[OnText] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> GenerateTextResult:
    """ストリーミング対応版 generate_text。

    on_text が指定され、かつ model が do_stream を持つ場合のみ
    ストリーミングする。それ以外は do_generate に委譲する。
    """
    params = GenerateParams(
        messages=messages,
        tools=tools,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if on_text is not None and hasattr(model, "do_stream"):
        return await model.do_stream(params, on_text)

    result = await model.do_generate(params)
    if on_text is not None and result.text:
        on_text(result.text)
    return result


import json
import os

from ..providers import anthropic_provider as _ap
from ..providers import openai_provider as _op
from ..providers.factory import create_model_from_env


def _create_streaming_anthropic(api_key: Optional[str], model_id: str) -> LanguageModel:
    """Anthropic のストリーミング対応モデル。

    メッセージ変換・finish_reason マッピングはコアの
    anthropic_provider のモジュールレベル関数を再利用する。
    """
    from anthropic import AsyncAnthropic, APIError  # 遅延 import (コアと同方針)

    from ..types import LLMApiError, ToolCall, Usage

    client = AsyncAnthropic(
        api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"), max_retries=0
    )

    class _StreamingAnthropicModel:
        async def do_generate(self, params: GenerateParams) -> GenerateTextResult:
            # ストリーミングせず一括生成 (on_text 無し経路用)。
            return await self.do_stream(params, lambda _t: None)

        async def do_stream(
            self, params: GenerateParams, on_text: OnText
        ) -> GenerateTextResult:
            system_messages = [
                m.content for m in params.messages if m.role == "system"
            ]
            kwargs: dict = dict(
                model=model_id,
                messages=_ap._convert_messages(params.messages),
                max_tokens=params.max_tokens or 4096,
            )
            if system_messages:
                kwargs["system"] = "\n".join(system_messages)
            if params.temperature is not None:
                kwargs["temperature"] = params.temperature
            if params.tools:
                kwargs["tools"] = [
                    {
                        "name": t.name,
                        "description": t.description,
                        "input_schema": t.parameters,
                    }
                    for t in params.tools
                ]

            try:
                async with client.messages.stream(**kwargs) as stream:
                    async for event in stream:
                        # text delta だけを逐次 on_text に流す
                        if (
                            getattr(event, "type", "") == "content_block_delta"
                            and getattr(event.delta, "type", "") == "text_delta"
                        ):
                            on_text(event.delta.text)
                    response = await stream.get_final_message()
            except APIError as error:
                raise LLMApiError(
                    status=getattr(error, "status_code", 500) or 500,
                    provider="anthropic",
                    code=getattr(error, "type", None),
                    message=str(error),
                    raw=error,
                ) from error

            # 最終メッセージからコアと同じ形で結果を組み立てる
            text = "".join(
                getattr(b, "text", "")
                for b in response.content
                if getattr(b, "type", "") == "text"
            )
            tool_use = [
                b for b in response.content if getattr(b, "type", "") == "tool_use"
            ]
            tool_calls = [
                ToolCall(tool_call_id=b.id, name=b.name, args=dict(b.input or {}))
                for b in tool_use
            ] or None
            usage = Usage(
                prompt_tokens=getattr(response.usage, "input_tokens", None),
                completion_tokens=getattr(response.usage, "output_tokens", None),
                total_tokens=(response.usage.input_tokens or 0)
                + (response.usage.output_tokens or 0)
                if response.usage
                else None,
            )
            return GenerateTextResult(
                text=text,
                finish_reason=_ap._map_finish_reason(response.stop_reason),
                tool_calls=tool_calls,
                usage=usage,
            )

    return _StreamingAnthropicModel()


def _create_streaming_openai(api_key: Optional[str], model_id: str) -> LanguageModel:
    """OpenAI のストリーミング対応モデル。

    メッセージ変換・finish_reason マッピングはコアの
    openai_provider のモジュールレベル関数を再利用する。
    (openai_provider にはツール変換専用の関数が無いため、
    ツール定義の変換はコアの do_generate と同じインライン形式を踏襲する)
    """
    from openai import AsyncOpenAI, APIError  # 遅延 import (コアと同方針)

    from ..types import LLMApiError, ToolCall, Usage

    client = AsyncOpenAI(
        api_key=api_key or os.environ.get("OPENAI_API_KEY"), max_retries=0
    )

    class _StreamingOpenAIModel:
        async def do_generate(self, params: GenerateParams) -> GenerateTextResult:
            # ストリーミングせず一括生成 (on_text 無し経路用)。
            return await self.do_stream(params, lambda _t: None)

        async def do_stream(
            self, params: GenerateParams, on_text: OnText
        ) -> GenerateTextResult:
            openai_tools = (
                [
                    {
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        },
                    }
                    for t in params.tools
                ]
                if params.tools
                else None
            )

            kwargs: dict = dict(
                model=model_id,
                messages=_op._convert_messages(params.messages),
                stream=True,
                stream_options={"include_usage": True},
            )
            if params.temperature is not None:
                kwargs["temperature"] = params.temperature
            if params.max_tokens is not None:
                kwargs["max_completion_tokens"] = params.max_tokens
            if openai_tools:
                kwargs["tools"] = openai_tools

            text_parts: list = []
            finish_reason: Optional[str] = None
            usage_obj = None
            # index -> {"id", "name", "arguments"}
            tool_call_deltas: dict = {}

            try:
                stream = await client.chat.completions.create(**kwargs)
                async for chunk in stream:
                    if chunk.usage is not None:
                        usage_obj = chunk.usage
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    if choice.finish_reason:
                        finish_reason = choice.finish_reason
                    delta = choice.delta
                    if delta is None:
                        continue
                    if delta.content:
                        text_parts.append(delta.content)
                        on_text(delta.content)
                    if getattr(delta, "tool_calls", None):
                        for tc_delta in delta.tool_calls:
                            entry = tool_call_deltas.setdefault(
                                tc_delta.index,
                                {"id": None, "name": None, "arguments": ""},
                            )
                            if tc_delta.id:
                                entry["id"] = tc_delta.id
                            if tc_delta.function:
                                if tc_delta.function.name:
                                    entry["name"] = tc_delta.function.name
                                if tc_delta.function.arguments:
                                    entry["arguments"] += tc_delta.function.arguments
            except APIError as error:
                raise LLMApiError(
                    status=getattr(error, "status_code", 500) or 500,
                    provider="openai",
                    code=getattr(error, "code", None),
                    message=str(error),
                    raw=error,
                ) from error

            tool_calls: Optional[list] = None
            if tool_call_deltas:
                tool_calls = []
                for entry in tool_call_deltas.values():
                    try:
                        args = json.loads(entry["arguments"] or "{}")
                    except json.JSONDecodeError:
                        args = {"_raw": entry["arguments"]}
                    tool_calls.append(
                        ToolCall(
                            tool_call_id=entry["id"],
                            name=entry["name"],
                            args=args,
                        )
                    )

            usage = None
            if usage_obj is not None:
                usage = Usage(
                    prompt_tokens=usage_obj.prompt_tokens,
                    completion_tokens=usage_obj.completion_tokens,
                    total_tokens=usage_obj.total_tokens,
                )

            return GenerateTextResult(
                text="".join(text_parts),
                finish_reason=_op._map_finish_reason(finish_reason),
                tool_calls=tool_calls,
                usage=usage,
            )

    return _StreamingOpenAIModel()


def create_streaming_model_from_env() -> LanguageModel:
    """環境変数からストリーミング対応モデルを構築する。

    anthropic / openai → do_stream 付きモデル。
    google / 未知 → コアの create_model_from_env() にフォールバック
    (グレースフルデグラデーション)。
    """
    provider_name = (os.environ.get("LLM_PROVIDER") or "anthropic").lower()
    model_id = os.environ.get("LLM_MODEL")
    api_key = os.environ.get("LLM_API_KEY")

    if provider_name == "anthropic":
        return _create_streaming_anthropic(
            api_key, model_id or "claude-sonnet-4-5-20250109"
        )
    if provider_name == "openai":
        return _create_streaming_openai(api_key, model_id or "gpt-5-mini")
    # google および未知のプロバイダーは非ストリーミングにフォールバック
    return create_model_from_env()
