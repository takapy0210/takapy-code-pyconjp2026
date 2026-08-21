"""tests/test_subagent.py — task ツール (サブエージェント) の検証。"""
from __future__ import annotations

from typing import List

import pytest

from takapy_code.types import GenerateParams, GenerateTextResult, ToolCall
from takapy_code.ext.subagent import create_task_tool


class _FakeModel:
    def __init__(self, scripted: List[GenerateTextResult]) -> None:
        self._responses = list(scripted)

    async def do_generate(self, params: GenerateParams) -> GenerateTextResult:
        if not self._responses:
            raise AssertionError("FakeModel: 応答スクリプトが尽きました")
        return self._responses.pop(0)


@pytest.mark.asyncio
async def test_task_tool_runs_fresh_agent_and_returns_text() -> None:
    model = _FakeModel(
        [GenerateTextResult(text="調査結果です", finish_reason="stop")]
    )
    task_tool = create_task_tool(model)
    assert task_tool.name == "task"
    assert task_tool.needs_approval is False
    result = await task_tool.execute(
        {"description": "調査", "prompt": "README を調べて"}
    )
    assert "調査結果です" in result


@pytest.mark.asyncio
async def test_task_tool_default_subtools_are_read_only() -> None:
    """デフォルトのサブツールは readFile のみ = task ツール自身を含まない。"""
    captured_tools = []

    class _CapturingModel:
        async def do_generate(self, params: GenerateParams) -> GenerateTextResult:
            captured_tools.append([t.name for t in (params.tools or [])])
            return GenerateTextResult(text="ok", finish_reason="stop")

    task_tool = create_task_tool(_CapturingModel())
    await task_tool.execute({"prompt": "x"})
    assert captured_tools == [["readFile"]]  # task が無い = 再帰は深さ 1 で停止


@pytest.mark.asyncio
async def test_task_tool_truncates_long_output() -> None:
    model = _FakeModel(
        [GenerateTextResult(text="x" * 10_000, finish_reason="stop")]
    )
    task_tool = create_task_tool(model)
    result = await task_tool.execute({"prompt": "long"})
    assert len(result) <= 4000


@pytest.mark.asyncio
async def test_task_tool_reports_max_steps_cutoff() -> None:
    """max_steps 到達時は打ち切られた旨を親に返す。"""
    responses = [
        GenerateTextResult(
            text=f"step{i}",
            finish_reason="tool_calls",
            tool_calls=[
                ToolCall(tool_call_id=f"c{i}", name="readFile", args={"path": "x"})
            ],
        )
        for i in range(5)
    ]
    task_tool = create_task_tool(_FakeModel(responses), max_steps=3)
    result = await task_tool.execute({"prompt": "loop"})
    assert "打ち切" in result
