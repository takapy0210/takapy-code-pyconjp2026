"""tests/test_streaming.py — stream_generate のフォールバック検証 (実 API なし)。"""
from __future__ import annotations

from typing import Callable, List

import pytest

from takapy_code.types import GenerateParams, GenerateTextResult, Message
from takapy_code.ext.streaming import stream_generate


class _FakeModel:
    """do_stream を持たない従来型モデル。"""

    def __init__(self, text: str = "hello world") -> None:
        self._text = text
        self.calls: List[GenerateParams] = []

    async def do_generate(self, params: GenerateParams) -> GenerateTextResult:
        self.calls.append(params)
        return GenerateTextResult(text=self._text, finish_reason="stop")


class _FakeStreamingModel:
    """do_stream を持つモデル。文字を 1 つずつ on_text に流す。"""

    def __init__(self, text: str = "streamed!") -> None:
        self._text = text
        self.stream_called = False

    async def do_generate(self, params: GenerateParams) -> GenerateTextResult:
        raise AssertionError("do_stream があるのに do_generate が呼ばれた")

    async def do_stream(
        self, params: GenerateParams, on_text: Callable[[str], None]
    ) -> GenerateTextResult:
        self.stream_called = True
        for ch in self._text:
            on_text(ch)
        return GenerateTextResult(text=self._text, finish_reason="stop")


@pytest.mark.asyncio
async def test_stream_generate_uses_do_stream_when_available() -> None:
    model = _FakeStreamingModel()
    chunks: List[str] = []
    result = await stream_generate(
        model, [Message(role="user", content="hi")], on_text=chunks.append
    )
    assert model.stream_called
    assert "".join(chunks) == "streamed!"
    assert result.text == "streamed!"


@pytest.mark.asyncio
async def test_stream_generate_falls_back_to_do_generate() -> None:
    model = _FakeModel(text="fallback text")
    chunks: List[str] = []
    result = await stream_generate(
        model, [Message(role="user", content="hi")], on_text=chunks.append
    )
    # フォールバック時は全文が一括で on_text に渡る
    assert chunks == ["fallback text"]
    assert result.text == "fallback text"


@pytest.mark.asyncio
async def test_stream_generate_without_on_text_uses_do_generate() -> None:
    model = _FakeModel()
    result = await stream_generate(model, [Message(role="user", content="hi")])
    assert result.text == "hello world"


from takapy_code.ext.streaming import create_streaming_model_from_env


def test_streaming_factory_google_falls_back(monkeypatch) -> None:
    """google はストリーミング非対応 → do_stream を持たないモデルが返る。"""
    monkeypatch.setenv("LLM_PROVIDER", "google")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key-not-used")
    model = create_streaming_model_from_env()
    assert not hasattr(model, "do_stream")


def test_streaming_factory_anthropic_has_do_stream(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-key-not-used")
    model = create_streaming_model_from_env()
    assert hasattr(model, "do_stream")


def test_streaming_factory_openai_has_do_stream(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-key-not-used")
    model = create_streaming_model_from_env()
    assert hasattr(model, "do_stream")
