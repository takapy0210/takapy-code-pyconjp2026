"""tests/test_compaction.py — コンテキスト圧縮の検証 (実 API なし)。"""
from __future__ import annotations

from typing import List

import pytest

from takapy_code.types import GenerateParams, GenerateTextResult, Message, ToolCall, Usage
from takapy_code.ext.compaction import CompactionConfig, should_compact, compact


def test_should_compact_uses_measured_usage() -> None:
    config = CompactionConfig(context_limit=1000, threshold=0.8)
    assert should_compact(Usage(prompt_tokens=900), [], config) is True
    assert should_compact(Usage(prompt_tokens=700), [], config) is False


def test_should_compact_estimates_from_chars_when_no_usage() -> None:
    config = CompactionConfig(context_limit=100, threshold=0.8)
    # 文字数 / 4 で推定: 400 文字 = 100 トークン > 80
    long_messages = [Message(role="user", content="x" * 400)]
    short_messages = [Message(role="user", content="x" * 100)]
    assert should_compact(None, long_messages, config) is True
    assert should_compact(None, short_messages, config) is False


def test_should_compact_ignores_usage_without_prompt_tokens() -> None:
    config = CompactionConfig(context_limit=100, threshold=0.8)
    assert should_compact(Usage(), [Message(role="user", content="x" * 400)], config) is True


class _FakeSummaryModel:
    def __init__(self, summary: str = "要約テキスト", fail: bool = False) -> None:
        self._summary = summary
        self._fail = fail
        self.calls: List[GenerateParams] = []

    async def do_generate(self, params: GenerateParams) -> GenerateTextResult:
        self.calls.append(params)
        if self._fail:
            raise RuntimeError("summary API down")
        return GenerateTextResult(text=self._summary, finish_reason="stop")


def _history(n_pairs: int) -> List[Message]:
    """system + user + (assistant(tool_calls) + tool) * n_pairs の履歴を作る。"""
    msgs = [
        Message(role="system", content="sys"),
        Message(role="user", content="task"),
    ]
    for i in range(n_pairs):
        msgs.append(
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(tool_call_id=f"c{i}", name="readFile", args={})],
            )
        )
        msgs.append(
            Message(role="tool", tool_call_id=f"c{i}", name="readFile", content=f"r{i}")
        )
    return msgs


@pytest.mark.asyncio
async def test_compact_replaces_old_history_with_summary() -> None:
    model = _FakeSummaryModel()
    messages = _history(10)  # 22 メッセージ
    config = CompactionConfig(keep_recent=4)
    result = await compact(model, messages, config)
    # [system, 要約 user, 直近...] の形になり、元より短い
    assert result[0].role == "system" and result[0].content == "sys"
    assert result[1].role == "user" and "要約テキスト" in result[1].content
    assert len(result) < len(messages)
    # 末尾は元の履歴の末尾と一致
    assert result[-1].content == "r9"


@pytest.mark.asyncio
async def test_compact_never_splits_tool_call_pair() -> None:
    """分割点が assistant(tool_calls)/tool ペアを引き裂かない。"""
    model = _FakeSummaryModel()
    messages = _history(10)
    # keep_recent=5 (奇数) だと素朴な分割は tool メッセージの直前で切れて
    # ペアを引き裂く。境界調整でズレることを確認する
    config = CompactionConfig(keep_recent=5)
    result = await compact(model, messages, config)
    # 要約 user の直後 (残された直近部分の先頭) が tool で始まってはいけない
    assert result[2].role != "tool"


@pytest.mark.asyncio
async def test_compact_returns_original_on_summary_failure(capsys) -> None:
    model = _FakeSummaryModel(fail=True)
    messages = _history(10)
    result = await compact(model, messages, CompactionConfig(keep_recent=4))
    assert result == messages  # 元の履歴のまま続行
    assert "圧縮" in capsys.readouterr().err  # 警告が出る


@pytest.mark.asyncio
async def test_compact_noop_when_history_short() -> None:
    model = _FakeSummaryModel()
    messages = _history(1)  # 4 メッセージ、圧縮対象なし
    result = await compact(model, messages, CompactionConfig(keep_recent=8))
    assert result == messages
    assert model.calls == []  # 要約呼び出しすらしない
