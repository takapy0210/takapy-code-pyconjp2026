"""
tests/test_agent.py — Agent クラスの動作検証。

実際の LLM を呼ばずにフェイクモデルで Agent クラスのロジックを検証する。
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import pytest

from takapy_code import Agent, AgentConfig, GenerateParams, GenerateTextResult, Tool, ToolCall
from takapy_code.core.approval import always_approve
from takapy_code.tools import set_workspace_root


# ---------------------------------------------------------------------------
# ヘルパ: 事前に応答スクリプトを設定するフェイクモデル
# ---------------------------------------------------------------------------


class _FakeModel:
    def __init__(self, scripted_responses: List[GenerateTextResult]) -> None:
        self._responses = list(scripted_responses)
        self.calls: List[GenerateParams] = []

    async def do_generate(self, params: GenerateParams) -> GenerateTextResult:
        self.calls.append(params)
        if not self._responses:
            raise AssertionError("FakeModel: 応答スクリプトが尽きました")
        return self._responses.pop(0)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_workspace(tmp_path: Path) -> Path:
    set_workspace_root(tmp_path)
    return tmp_path


# ---------------------------------------------------------------------------
# テスト
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_stops_when_no_tool_calls(tmp_workspace: Path) -> None:
    """ツール呼び出しが無ければ 1 ループで終了する。"""
    model = _FakeModel(
        [
            GenerateTextResult(
                text="やあ、こんにちは!",
                finish_reason="stop",
                tool_calls=None,
            )
        ]
    )
    agent = Agent(
        AgentConfig(
            name="t",
            instructions="test",
            model=model,
            tools=[],
            max_steps=5,
        )
    )
    result = await agent.generate("hello")
    assert result["text"] == "やあ、こんにちは!"
    assert result["steps"] == 1


@pytest.mark.asyncio
async def test_agent_runs_tool_then_returns_text(tmp_workspace: Path) -> None:
    """ツール呼び出しを受け、結果を会話履歴に追加して次ループで完了する。"""
    calls: List[str] = []

    async def fake_execute(args):
        calls.append(args.get("path", ""))
        return "file content"

    fake_tool = Tool(
        name="readFile",
        description="fake",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
        execute=fake_execute,
        needs_approval=False,
    )

    # 1 ループ目: tool_calls を要求
    # 2 ループ目: 最終的なテキスト応答
    model = _FakeModel(
        [
            GenerateTextResult(
                text="",
                finish_reason="tool_calls",
                tool_calls=[
                    ToolCall(tool_call_id="t1", name="readFile", args={"path": "x.txt"})
                ],
            ),
            GenerateTextResult(
                text="読み込みが完了しました",
                finish_reason="stop",
                tool_calls=None,
            ),
        ]
    )

    agent = Agent(
        AgentConfig(
            name="t",
            instructions="test",
            model=model,
            tools=[fake_tool],
            max_steps=5,
        )
    )
    result = await agent.generate("read x.txt")
    assert "完了しました" in result["text"]
    assert calls == ["x.txt"]


@pytest.mark.asyncio
async def test_agent_respects_max_steps(tmp_workspace: Path) -> None:
    """ツール呼び出しがずっと続いても max_steps で打ち切る。"""

    async def fake_execute(args):
        return "ok"

    tool = Tool(
        name="loop",
        description="x",
        parameters={"type": "object", "properties": {}},
        execute=fake_execute,
    )

    # 常に tool_calls を返し続けるモデル
    responses = []
    for i in range(10):
        responses.append(
            GenerateTextResult(
                text=f"step {i}",
                finish_reason="tool_calls",
                tool_calls=[ToolCall(tool_call_id=f"id{i}", name="loop", args={})],
            )
        )
    model = _FakeModel(responses)

    agent = Agent(
        AgentConfig(
            name="t",
            instructions="test",
            model=model,
            tools=[tool],
            max_steps=3,
        )
    )
    result = await agent.generate("loop forever")
    # max_steps=3 で打ち切られているはず
    assert result["steps"] == 3


@pytest.mark.asyncio
async def test_agent_skips_tool_when_approval_denied(tmp_workspace: Path) -> None:
    """needs_approval=True で承認関数が False を返すと、ツールは実行されない。"""
    executed = []

    async def fake_execute(args):
        executed.append(args)
        return "executed"

    tool = Tool(
        name="dangerous",
        description="x",
        parameters={"type": "object", "properties": {}},
        execute=fake_execute,
        needs_approval=True,
    )

    async def deny(_tool, _args):
        return False

    model = _FakeModel(
        [
            GenerateTextResult(
                text="",
                finish_reason="tool_calls",
                tool_calls=[ToolCall(tool_call_id="t1", name="dangerous", args={})],
            ),
            GenerateTextResult(
                text="諦めました",
                finish_reason="stop",
                tool_calls=None,
            ),
        ]
    )

    agent = Agent(
        AgentConfig(
            name="t",
            instructions="test",
            model=model,
            tools=[tool],
            max_steps=5,
            approval_func=deny,
        )
    )
    await agent.generate("run dangerous")
    assert executed == []


@pytest.mark.asyncio
async def test_agent_yolo_mode_skips_approval(tmp_workspace: Path) -> None:
    """always_approve を渡すと needs_approval=True でも実行される。"""
    executed = []

    async def fake_execute(args):
        executed.append(args)
        return "executed"

    tool = Tool(
        name="dangerous",
        description="x",
        parameters={"type": "object", "properties": {}},
        execute=fake_execute,
        needs_approval=True,
    )

    model = _FakeModel(
        [
            GenerateTextResult(
                text="",
                finish_reason="tool_calls",
                tool_calls=[ToolCall(tool_call_id="t1", name="dangerous", args={"k": "v"})],
            ),
            GenerateTextResult(
                text="done",
                finish_reason="stop",
                tool_calls=None,
            ),
        ]
    )

    agent = Agent(
        AgentConfig(
            name="t",
            instructions="test",
            model=model,
            tools=[tool],
            max_steps=5,
            approval_func=always_approve,
        )
    )
    await agent.generate("ok")
    assert executed == [{"k": "v"}]
