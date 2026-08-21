"""
takapy_code/providers/openai_provider.py

OpenAI Chat Completions API は以下の点で他社と異なる:
  - system はメッセージ配列内に role:'system' として含める
  - ツール結果は tool ロール + tool_call_id で送る
  - ツール定義は tools: [{ type:'function', function:{...} }] 形式
  - tool_calls.function.arguments は JSON 文字列なので json.loads する必要がある
"""

from __future__ import annotations

import json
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


def _convert_messages(messages: List[Message]) -> List[Dict[str, Any]]:
    """takapy-code Message → OpenAI Chat Completions 形式へ変換。"""
    converted: List[Dict[str, Any]] = []
    for m in messages:
        if m.role == "tool":
            # OpenAI: tool ロール + tool_call_id
            converted.append(
                {
                    "role": "tool",
                    "tool_call_id": m.tool_call_id,
                    "content": m.content,
                }
            )
            continue
        if m.role == "assistant" and m.tool_calls:
            converted.append(
                {
                    "role": "assistant",
                    "content": m.content or None,
                    "tool_calls": [
                        {
                            "id": tc.tool_call_id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                # OpenAI は引数を JSON 文字列で受け取る
                                "arguments": json.dumps(tc.args, ensure_ascii=False),
                            },
                        }
                        for tc in m.tool_calls
                    ],
                }
            )
            continue
        converted.append({"role": m.role, "content": m.content})
    return converted


def _map_finish_reason(reason: Optional[str]) -> FinishReason:
    """OpenAI の finish_reason を統一型にマッピング。"""
    if reason == "stop":
        return "stop"
    if reason == "length":
        return "length"
    if reason == "content_filter":
        return "content_filter"
    if reason == "tool_calls":
        return "tool_calls"
    return "stop"


def create_openai(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    max_retries: Optional[int] = None,
) -> Provider:
    """OpenAI プロバイダーを生成。"""

    try:
        from openai import AsyncOpenAI, APIError  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "openai SDK がインストールされていません。 "
            "`pip install openai` を実行してください。"
        ) from exc

    client = AsyncOpenAI(
        api_key=api_key or os.environ.get("OPENAI_API_KEY"),
        base_url=base_url,
        max_retries=0 if max_retries is None else max_retries,
    )

    def _provider(model_id: str) -> LanguageModel:
        class _OpenAIModel:
            async def do_generate(
                self, params: GenerateParams
            ) -> GenerateTextResult:
                # ツール定義を OpenAI 形式に変換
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

                try:
                    kwargs: Dict[str, Any] = dict(
                        model=model_id,
                        messages=_convert_messages(params.messages),
                    )
                    if params.temperature is not None:
                        kwargs["temperature"] = params.temperature
                    if params.max_tokens is not None:
                        kwargs["max_completion_tokens"] = params.max_tokens
                    if openai_tools:
                        kwargs["tools"] = openai_tools

                    completion = await client.chat.completions.create(**kwargs)
                except APIError as error:  # type: ignore
                    raise LLMApiError(
                        status=getattr(error, "status_code", 500) or 500,
                        provider="openai",
                        code=getattr(error, "code", None),
                        message=str(error),
                        raw=error,
                    ) from error

                if not completion.choices:
                    raise LLMApiError(
                        status=500,
                        provider="openai",
                        message="API からの応答がありません",
                    )

                choice = completion.choices[0]
                message = choice.message

                tool_calls: Optional[List[ToolCall]] = None
                if getattr(message, "tool_calls", None):
                    tool_calls = []
                    for tc in message.tool_calls:
                        # arguments は JSON 文字列
                        try:
                            args = json.loads(tc.function.arguments or "{}")
                        except json.JSONDecodeError:
                            args = {"_raw": tc.function.arguments}
                        tool_calls.append(
                            ToolCall(
                                tool_call_id=tc.id,
                                name=tc.function.name,
                                args=args,
                            )
                        )

                usage = None
                if completion.usage is not None:
                    usage = Usage(
                        prompt_tokens=completion.usage.prompt_tokens,
                        completion_tokens=completion.usage.completion_tokens,
                        total_tokens=completion.usage.total_tokens,
                    )

                return GenerateTextResult(
                    text=message.content or "",
                    finish_reason=_map_finish_reason(choice.finish_reason),
                    tool_calls=tool_calls,
                    usage=usage,
                )

        return _OpenAIModel()

    return _provider
