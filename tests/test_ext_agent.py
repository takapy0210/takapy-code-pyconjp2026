"""tests/test_ext_agent.py — ExtAgent の思考ループ検証 (実 API なし)。"""
from __future__ import annotations

import asyncio
from typing import List

import pytest

from takapy_code.types import (
    GenerateParams,
    GenerateTextResult,
    Message,
    Tool,
    ToolCall,
    Usage,
)
from takapy_code.ext.agent import ExtAgent, ExtAgentConfig
from takapy_code.ext.compaction import CompactionConfig
from takapy_code.ext.hooks import HookDecision


class _FakeModel:
    def __init__(self, scripted: List[GenerateTextResult]) -> None:
        self._responses = list(scripted)
        self.calls: List[GenerateParams] = []

    async def do_generate(self, params: GenerateParams) -> GenerateTextResult:
        self.calls.append(params)
        if not self._responses:
            raise AssertionError("FakeModel: 応答スクリプトが尽きました")
        return self._responses.pop(0)


def _text_result(text: str, usage: Usage = None) -> GenerateTextResult:
    return GenerateTextResult(text=text, finish_reason="stop", usage=usage)


@pytest.mark.asyncio
async def test_ext_agent_returns_usage() -> None:
    model = _FakeModel([_text_result("done", usage=Usage(prompt_tokens=123))])
    agent = ExtAgent(
        ExtAgentConfig(name="t", instructions="test", model=model, tools=[])
    )
    result = await agent.generate("hi")
    assert result["text"] == "done"
    assert result["usage"].prompt_tokens == 123


@pytest.mark.asyncio
async def test_ext_agent_carries_over_messages() -> None:
    """前ターンの messages を渡すと履歴が引き継がれる (REPL の核)。"""
    model = _FakeModel([_text_result("turn1"), _text_result("turn2")])
    agent = ExtAgent(
        ExtAgentConfig(name="t", instructions="sys", model=model, tools=[])
    )
    r1 = await agent.generate("first")
    r2 = await agent.generate("second", messages=r1["messages"])
    # 2 ターン目のモデル入力に 1 ターン目の user/assistant が含まれる
    sent = model.calls[1].messages
    contents = [m.content for m in sent]
    assert "first" in contents and "turn1" in contents and "second" in contents
    # system は先頭に 1 つだけ
    assert [m.role for m in sent].count("system") == 1
    assert r2["text"] == "turn2"


@pytest.mark.asyncio
async def test_ext_agent_streams_via_on_text() -> None:
    model = _FakeModel([_text_result("hello")])
    agent = ExtAgent(
        ExtAgentConfig(name="t", instructions="sys", model=model, tools=[])
    )
    chunks: List[str] = []
    await agent.generate("hi", on_text=chunks.append)
    # do_stream 無しモデルはフォールバックで全文一括
    assert "".join(chunks) == "hello"


@pytest.mark.asyncio
async def test_ext_agent_runs_tools_like_core() -> None:
    executed = []

    async def fake_execute(args):
        executed.append(args)
        return "tool ok"

    tool = Tool(
        name="readFile",
        description="fake",
        parameters={"type": "object", "properties": {}},
        execute=fake_execute,
    )
    model = _FakeModel(
        [
            GenerateTextResult(
                text="",
                finish_reason="tool_calls",
                tool_calls=[ToolCall(tool_call_id="t1", name="readFile", args={"p": 1})],
            ),
            _text_result("finished"),
        ]
    )
    agent = ExtAgent(
        ExtAgentConfig(name="t", instructions="sys", model=model, tools=[tool])
    )
    result = await agent.generate("go")
    assert executed == [{"p": 1}]
    assert result["text"] == "finished"
    assert result["steps"] == 2


@pytest.mark.asyncio
async def test_ext_agent_compacts_when_over_threshold() -> None:
    """前ステップの Usage が閾値超過なら、次ステップ冒頭で履歴が圧縮される。"""
    tool_result = GenerateTextResult(
        text="",
        finish_reason="tool_calls",
        tool_calls=[ToolCall(tool_call_id="c1", name="noop", args={})],
        usage=Usage(prompt_tokens=999),  # limit=1000 * 0.8 を超過
    )
    responses = [tool_result]
    # 圧縮の要約呼び出し (tools 無し) + 最終応答
    responses.append(GenerateTextResult(text="要約です", finish_reason="stop"))
    responses.append(GenerateTextResult(text="done", finish_reason="stop"))
    model = _FakeModel(responses)

    async def noop_execute(args):
        return "ok " * 50

    tool = Tool(
        name="noop",
        description="x",
        parameters={"type": "object", "properties": {}},
        execute=noop_execute,
    )
    agent = ExtAgent(
        ExtAgentConfig(
            name="t",
            instructions="sys",
            model=model,
            tools=[tool],
            compaction=CompactionConfig(context_limit=1000, keep_recent=2),
        )
    )
    result = await agent.generate("long task")
    assert result["text"] == "done"
    # 2 回目の "エージェント" 呼び出し (= 3 回目のモデル呼び出し) の入力に
    # 要約 user メッセージが含まれている
    final_call_contents = [m.content for m in model.calls[-1].messages]
    assert any("これまでの会話の要約" in c for c in final_call_contents)


@pytest.mark.asyncio
async def test_ext_agent_no_compaction_when_config_none() -> None:
    model = _FakeModel([_text_result("done", usage=Usage(prompt_tokens=10**9))])
    agent = ExtAgent(
        ExtAgentConfig(name="t", instructions="sys", model=model, tools=[])
    )
    result = await agent.generate("hi")
    assert result["text"] == "done"
    assert len(model.calls) == 1  # 要約呼び出しは発生しない


@pytest.mark.asyncio
async def test_ext_agent_runs_consecutive_task_calls_in_parallel() -> None:
    """連続する task 呼び出しは gather で並列実行される。

    並列性の検証: 各実行が「他の実行と同時に生きていた瞬間」を
    イベントで観測する。逐次実行ならデッドロックせず単に失敗する。
    """
    started = []
    release = asyncio.Event()

    async def slow_task(args):
        started.append(args["prompt"])
        if len(started) == 2:
            release.set()  # 2 つ同時に走っていることが確定
        await asyncio.wait_for(release.wait(), timeout=2.0)
        return f"done:{args['prompt']}"

    task_tool = Tool(
        name="task",
        description="fake task",
        parameters={"type": "object", "properties": {}},
        execute=slow_task,
    )
    model = _FakeModel(
        [
            GenerateTextResult(
                text="",
                finish_reason="tool_calls",
                tool_calls=[
                    ToolCall(tool_call_id="a", name="task", args={"prompt": "A"}),
                    ToolCall(tool_call_id="b", name="task", args={"prompt": "B"}),
                ],
            ),
            _text_result("all done"),
        ]
    )
    agent = ExtAgent(
        ExtAgentConfig(name="t", instructions="sys", model=model, tools=[task_tool])
    )
    result = await agent.generate("investigate")
    assert result["text"] == "all done"
    assert sorted(started) == ["A", "B"]
    # tool 結果は呼び出し順に会話履歴へ入る
    tool_msgs = [m for m in result["messages"] if m.role == "tool"]
    assert [m.tool_call_id for m in tool_msgs] == ["a", "b"]
    # 両方の実行が実際に成功した(逐次実行ならタイムアウトエラーになる)
    assert [m.content for m in tool_msgs] == ["done:A", "done:B"]


@pytest.mark.asyncio
async def test_ext_agent_non_task_tools_stay_sequential() -> None:
    """task 以外のツールは従来どおり逐次実行される。"""
    order = []

    async def record(args):
        order.append(args["n"])
        return "ok"

    tool = Tool(
        name="readFile",
        description="x",
        parameters={"type": "object", "properties": {}},
        execute=record,
    )
    model = _FakeModel(
        [
            GenerateTextResult(
                text="",
                finish_reason="tool_calls",
                tool_calls=[
                    ToolCall(tool_call_id="1", name="readFile", args={"n": 1}),
                    ToolCall(tool_call_id="2", name="readFile", args={"n": 2}),
                ],
            ),
            _text_result("done"),
        ]
    )
    agent = ExtAgent(
        ExtAgentConfig(name="t", instructions="sys", model=model, tools=[tool])
    )
    await agent.generate("go")
    assert order == [1, 2]


def _approval_tool(executed: list) -> Tool:
    async def _exec(args):
        executed.append(args)
        return "executed"

    return Tool(
        name="execCommand",
        description="x",
        parameters={"type": "object", "properties": {}},
        execute=_exec,
        needs_approval=True,
    )


def _one_call_model(name: str = "execCommand") -> "_FakeModel":
    return _FakeModel(
        [
            GenerateTextResult(
                text="",
                finish_reason="tool_calls",
                tool_calls=[
                    ToolCall(tool_call_id="t1", name=name, args={"command": "rm x"})
                ],
            ),
            _text_result("done"),
        ]
    )


@pytest.mark.asyncio
async def test_pre_hook_deny_skips_approval_and_execution() -> None:
    """pre-hook が deny したら承認プロンプトすら出ず、理由が LLM に返る。"""
    executed: list = []
    approval_called: list = []

    async def spy_approval(tool_name, args):
        approval_called.append(tool_name)
        return True

    async def deny_hook(tool_name, args) -> HookDecision:
        return HookDecision(allow=False, reason="危険なコマンドです")

    model = _one_call_model()
    agent = ExtAgent(
        ExtAgentConfig(
            name="t",
            instructions="sys",
            model=model,
            tools=[_approval_tool(executed)],
            approval_func=spy_approval,
            pre_tool_hooks=[deny_hook],
        )
    )
    result = await agent.generate("run")
    assert executed == []
    assert approval_called == []  # フック拒否時は承認に到達しない
    tool_msg = next(m for m in result["messages"] if m.role == "tool")
    assert "危険なコマンド" in tool_msg.content


@pytest.mark.asyncio
async def test_hooks_run_even_in_yolo_mode() -> None:
    """フックは yolo モードでも必ず通る (二層防御)。"""
    executed: list = []

    async def deny_hook(tool_name, args) -> HookDecision:
        return HookDecision(allow=False, reason="ブロック")

    agent = ExtAgent(
        ExtAgentConfig(
            name="t",
            instructions="sys",
            model=_one_call_model(),
            tools=[_approval_tool(executed)],
            permission_mode="yolo",
            pre_tool_hooks=[deny_hook],
        )
    )
    await agent.generate("run")
    assert executed == []


@pytest.mark.asyncio
async def test_hook_exception_is_fail_closed() -> None:
    """フック自体が例外を投げたら拒否扱い (安全装置は壊れたら閉じる)。"""
    executed: list = []

    async def broken_hook(tool_name, args) -> HookDecision:
        raise RuntimeError("hook crashed")

    agent = ExtAgent(
        ExtAgentConfig(
            name="t",
            instructions="sys",
            model=_one_call_model(),
            tools=[_approval_tool(executed)],
            permission_mode="yolo",
            pre_tool_hooks=[broken_hook],
        )
    )
    result = await agent.generate("run")
    assert executed == []
    tool_msg = next(m for m in result["messages"] if m.role == "tool")
    assert "フック" in tool_msg.content


@pytest.mark.asyncio
async def test_plan_mode_denies_with_plan_message() -> None:
    executed: list = []
    agent = ExtAgent(
        ExtAgentConfig(
            name="t",
            instructions="sys",
            model=_one_call_model(),
            tools=[_approval_tool(executed)],
            permission_mode="plan",
        )
    )
    result = await agent.generate("run")
    assert executed == []
    tool_msg = next(m for m in result["messages"] if m.role == "tool")
    assert "plan モード" in tool_msg.content


@pytest.mark.asyncio
async def test_post_hooks_receive_results() -> None:
    seen: list = []

    async def record_hook(tool_name, args, result) -> None:
        seen.append((tool_name, result))

    executed: list = []
    agent = ExtAgent(
        ExtAgentConfig(
            name="t",
            instructions="sys",
            model=_one_call_model(),
            tools=[_approval_tool(executed)],
            permission_mode="yolo",
            post_tool_hooks=[record_hook],
        )
    )
    await agent.generate("run")
    assert seen == [("execCommand", "executed")]
