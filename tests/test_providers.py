"""
tests/test_providers.py — プロバイダーのメッセージ変換層を検証する。

実 API は呼ばずに、純粋関数 (_convert_messages, _map_finish_reason) を
直接テストする。
"""

from __future__ import annotations

import pytest

from takapy_code.types import Message, ToolCall
from takapy_code.providers.anthropic_provider import (
    _convert_messages as anth_convert,
    _map_finish_reason as anth_map,
)
from takapy_code.providers.openai_provider import (
    _convert_messages as oai_convert,
    _map_finish_reason as oai_map,
)
from takapy_code.providers.google_provider import (
    _convert_messages as g_convert,
    _map_finish_reason as g_map,
)


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------


def test_anthropic_removes_system_messages() -> None:
    out = anth_convert(
        [
            Message(role="system", content="sys"),
            Message(role="user", content="hi"),
        ]
    )
    assert out == [{"role": "user", "content": "hi"}]


def test_anthropic_tool_result_uses_user_role() -> None:
    out = anth_convert(
        [Message(role="tool", tool_call_id="t1", name="readFile", content="hello")]
    )
    assert out == [
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "hello"}
            ],
        }
    ]


def test_anthropic_assistant_with_tool_use() -> None:
    out = anth_convert(
        [
            Message(
                role="assistant",
                content="thinking...",
                tool_calls=[ToolCall(tool_call_id="t1", name="readFile", args={"path": "x"})],
            )
        ]
    )
    assert out[0]["role"] == "assistant"
    assert out[0]["content"][0] == {"type": "text", "text": "thinking..."}
    assert out[0]["content"][1] == {
        "type": "tool_use",
        "id": "t1",
        "name": "readFile",
        "input": {"path": "x"},
    }


def test_anthropic_map_finish_reason() -> None:
    assert anth_map("end_turn") == "stop"
    assert anth_map("tool_use") == "tool_calls"
    assert anth_map("max_tokens") == "length"
    assert anth_map(None) == "stop"


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------


def test_openai_tool_result_uses_tool_role() -> None:
    out = oai_convert(
        [Message(role="tool", tool_call_id="t1", name="readFile", content="hi")]
    )
    assert out == [{"role": "tool", "tool_call_id": "t1", "content": "hi"}]


def test_openai_serializes_tool_calls_as_json_string() -> None:
    out = oai_convert(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(tool_call_id="t1", name="f", args={"k": 1})],
            )
        ]
    )
    assert out[0]["tool_calls"][0]["function"]["arguments"] == '{"k": 1}'


def test_openai_map_finish_reason() -> None:
    assert oai_map("stop") == "stop"
    assert oai_map("length") == "length"
    assert oai_map("tool_calls") == "tool_calls"
    assert oai_map("content_filter") == "content_filter"
    assert oai_map(None) == "stop"


# ---------------------------------------------------------------------------
# Google
# ---------------------------------------------------------------------------


def test_google_uses_model_role_for_assistant() -> None:
    out = g_convert(
        [
            Message(role="user", content="hi"),
            Message(role="assistant", content="hello"),
        ]
    )
    assert out == [
        {"role": "user", "parts": [{"text": "hi"}]},
        {"role": "model", "parts": [{"text": "hello"}]},
    ]


def test_google_tool_result_uses_function_response() -> None:
    out = g_convert(
        [Message(role="tool", tool_call_id="t1", name="readFile", content="hi")]
    )
    assert out == [
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"name": "readFile", "response": {"result": "hi"}}}
            ],
        }
    ]


def test_google_map_finish_reason_marks_function_calls() -> None:
    assert g_map("STOP", has_function_call=True) == "tool_calls"
    assert g_map("STOP", has_function_call=False) == "stop"
    assert g_map("MAX_TOKENS", has_function_call=False) == "length"
    assert g_map("SAFETY", has_function_call=False) == "content_filter"
