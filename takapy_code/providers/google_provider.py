"""
takapy_code/providers/google_provider.py

Google Gemini API は他社と次の点で異なる:
  - メッセージは role + parts 構造を持つ
  - assistant の代わりに model ロール
  - ツール定義は functionDeclarations 配列にネスト
  - ツール結果は user ロール + functionResponse part
  - functionCall に ID を返さないので、こちらで生成する必要がある
  - 終了理由は大文字 (STOP / MAX_TOKENS / SAFETY …)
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


def _convert_messages(messages: List[Message]) -> List[Dict[str, Any]]:
    """takapy-code Message → Google Gemini contents 形式へ変換。

    system メッセージは除外 (systemInstruction として別途渡される)。
    """
    contents: List[Dict[str, Any]] = []
    for m in messages:
        if m.role == "system":
            continue
        if m.role == "tool":
            # ツール結果は user ロール + functionResponse part
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": m.name or "",
                                "response": {"result": m.content},
                            }
                        }
                    ],
                }
            )
            continue
        if m.role == "assistant" and m.tool_calls:
            parts: List[Dict[str, Any]] = []
            if m.content:
                parts.append({"text": m.content})
            for tc in m.tool_calls:
                parts.append(
                    {"functionCall": {"name": tc.name, "args": tc.args}}
                )
            contents.append({"role": "model", "parts": parts})
            continue
        # 通常のメッセージ (assistant -> model, user -> user)
        role = "model" if m.role == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": m.content}]})
    return contents


def _map_finish_reason(reason: Optional[str], has_function_call: bool) -> FinishReason:
    """Google の finishReason を統一型にマッピング。"""
    if has_function_call:
        # Gemini は function call 時に明示的なフラグを返さないので手動判定
        return "tool_calls"
    upper = (reason or "").upper()
    if upper == "STOP":
        return "stop"
    if upper == "MAX_TOKENS":
        return "length"
    if upper == "SAFETY":
        return "content_filter"
    return "stop"


def create_google(api_key: Optional[str] = None) -> Provider:
    """Google Gemini プロバイダーを生成。"""

    try:
        from google import genai  # type: ignore
        from google.genai import types as g_types  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "google-genai SDK がインストールされていません。 "
            "`pip install google-genai` を実行してください。"
        ) from exc

    client = genai.Client(
        api_key=api_key or os.environ.get("GEMINI_API_KEY"),
    )

    def _provider(model_id: str) -> LanguageModel:
        class _GoogleModel:
            async def do_generate(
                self, params: GenerateParams
            ) -> GenerateTextResult:
                # system メッセージを抽出して systemInstruction として渡す
                system_messages = [
                    m.content for m in params.messages if m.role == "system"
                ]
                system_instruction = "\n".join(system_messages) or None

                # ツール定義を Gemini 形式に変換
                gemini_tools = None
                if params.tools:
                    gemini_tools = [
                        {
                            "functionDeclarations": [
                                {
                                    "name": t.name,
                                    "description": t.description,
                                    "parameters": t.parameters,
                                }
                                for t in params.tools
                            ]
                        }
                    ]

                config: Dict[str, Any] = {}
                if system_instruction:
                    config["system_instruction"] = system_instruction
                if params.temperature is not None:
                    config["temperature"] = params.temperature
                if params.max_tokens is not None:
                    config["max_output_tokens"] = params.max_tokens
                if gemini_tools:
                    config["tools"] = gemini_tools

                try:
                    # google-genai SDK は async でないため、to_thread で逃がす
                    import asyncio

                    response = await asyncio.to_thread(
                        client.models.generate_content,
                        model=model_id,
                        contents=_convert_messages(params.messages),
                        config=config or None,
                    )
                except Exception as error:
                    raise LLMApiError(
                        status=500,
                        provider="google",
                        code=getattr(error, "code", None),
                        message=str(error),
                        raw=error,
                    ) from error

                candidate = (response.candidates or [None])[0]
                if candidate is None:
                    raise LLMApiError(
                        status=500,
                        provider="google",
                        message="候補がありません",
                    )

                parts = list(getattr(candidate.content, "parts", []) or [])

                # parts からテキストと functionCall を分離
                text_parts: List[str] = []
                function_call_parts: List[Any] = []
                for p in parts:
                    if getattr(p, "text", None):
                        text_parts.append(p.text)
                    if getattr(p, "function_call", None):
                        function_call_parts.append(p.function_call)
                text = "".join(text_parts)

                tool_calls: Optional[List[ToolCall]] = None
                if function_call_parts:
                    tool_calls = []
                    for i, fc in enumerate(function_call_parts):
                        # Gemini は ID を返さないのでこちらで生成する
                        tool_calls.append(
                            ToolCall(
                                tool_call_id=f"call_{i}",
                                name=fc.name,
                                args=dict(fc.args or {}),
                            )
                        )

                usage = None
                if getattr(response, "usage_metadata", None):
                    um = response.usage_metadata
                    usage = Usage(
                        prompt_tokens=getattr(um, "prompt_token_count", None),
                        completion_tokens=getattr(
                            um, "candidates_token_count", None
                        ),
                        total_tokens=getattr(um, "total_token_count", None),
                    )

                return GenerateTextResult(
                    text=text,
                    finish_reason=_map_finish_reason(
                        getattr(candidate, "finish_reason", None),
                        len(function_call_parts) > 0,
                    ),
                    tool_calls=tool_calls,
                    usage=usage,
                )

        return _GoogleModel()

    return _provider
