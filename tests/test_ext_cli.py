"""tests/test_ext_cli.py — ext CLI の引数解釈とスラッシュコマンド。"""
from __future__ import annotations

import asyncio
import io
import os
import sys

import pytest

from takapy_code.ext import cli as ext_cli
from takapy_code.ext.cli import _parse_args


def test_parse_args_defaults() -> None:
    args = _parse_args([])
    assert args.task is None          # タスク省略 = REPL モード
    assert args.mode == "default"
    assert args.no_stream is False


def test_parse_args_one_shot_with_mode() -> None:
    args = _parse_args(["--mode", "plan", "do something"])
    assert args.task == "do something"
    assert args.mode == "plan"


def test_parse_args_yolo_alias_maps_to_mode() -> None:
    """--yolo は後方互換エイリアスとして --mode yolo に写像される。"""
    args = _parse_args(["--yolo", "task"])
    assert args.mode == "yolo"


def test_parse_args_rejects_unknown_mode() -> None:
    with pytest.raises(SystemExit):
        _parse_args(["--mode", "bogus"])


def test_parse_args_context_limit() -> None:
    args = _parse_args(["--context-limit", "50000"])
    assert args.context_limit == 50000


def test_parse_args_context_limit_default_none() -> None:
    assert _parse_args([]).context_limit is None


def test_parse_args_mcp_config() -> None:
    args = _parse_args(["--mcp-config", "mcp.json"])
    assert args.mcp_config == "mcp.json"
    assert _parse_args([]).mcp_config is None


def _open_pty():
    """疑似端末を開き、(書き込み側 fd, 読み出し側ストリーム) を返す。

    貼り付けの検出は「端末に次の行がもう届いているか」を見るため、
    StringIO では再現できない。実際の tty を相手にテストする。
    """
    master, slave = os.openpty()
    return master, os.fdopen(slave, "r", encoding="utf-8")


def test_read_prompt_coalesces_pasted_lines() -> None:
    """複数行の貼り付けは 1 つのプロンプトにまとまる (空行も保たれる)。"""
    master, stream = _open_pty()
    try:
        pasted = "迷路を書いて。\n\n以下のルールを守ること。\n- 壁は █ にする\n"
        os.write(master, pasted.encode("utf-8"))
        assert ext_cli._read_prompt(stream) == pasted
        # 続きの行を後続の readline (承認プロンプト) に残していないこと
        assert ext_cli._has_pending_input(stream, 0.05) is False
    finally:
        stream.close()
        os.close(master)


def test_read_prompt_returns_one_line_when_typed() -> None:
    """手入力 (1 行ずつ) では 1 行だけ読み、次の行を待ち続けない。"""
    master, stream = _open_pty()
    try:
        os.write(master, "1 回目\n".encode("utf-8"))
        assert ext_cli._read_prompt(stream) == "1 回目\n"
        os.write(master, "2 回目\n".encode("utf-8"))
        assert ext_cli._read_prompt(stream) == "2 回目\n"
    finally:
        stream.close()
        os.close(master)


def test_read_prompt_keeps_one_line_per_turn_for_piped_input() -> None:
    """パイプ入力 (非 tty) の挙動は変えない — 1 行 = 1 ターンのまま。"""
    stream = io.StringIO("1 行目\n2 行目\n")
    assert ext_cli._read_prompt(stream) == "1 行目\n"
    assert ext_cli._read_prompt(stream) == "2 行目\n"
    assert ext_cli._read_prompt(stream) == ""  # EOF


@pytest.mark.asyncio
async def test_approval_discards_leftover_input() -> None:
    """承認プロンプトは、取りこぼした行を y/n の答えとして読まない。

    これを入れないと、貼り付けの 2 行目が「y ではない入力」として扱われ、
    ユーザーが何もしていないのにツールが自動キャンセルされる。
    """
    master, stream = _open_pty()
    called = []

    async def _approve(tool_name, args):
        called.append(tool_name)
        return True

    try:
        os.write(master, "承認とは無関係の行\n".encode("utf-8"))
        wrapped = ext_cli._with_stdin_drain(_approve, stream)
        assert await wrapped("writeFile", {}) is True
        assert called == ["writeFile"]
        assert ext_cli._has_pending_input(stream, 0.05) is False
    finally:
        stream.close()
        os.close(master)


@pytest.mark.asyncio
async def test_approval_stays_quiet_for_blank_leftover_input() -> None:
    """貼り付け直後に押した Enter (空行) は黙って捨てる — 警告はノイズになる。"""
    master, stream = _open_pty()

    async def _approve(tool_name, args):
        return True

    try:
        os.write(master, "\n".encode("utf-8"))
        wrapped = ext_cli._with_stdin_drain(_approve, stream)
        assert await wrapped("writeFile", {}) is True
        assert ext_cli._has_pending_input(stream, 0.05) is False
    finally:
        stream.close()
        os.close(master)


@pytest.mark.asyncio
async def test_approval_warns_only_about_meaningful_leftover_input(capsys) -> None:
    """空行と一緒でも、中身のある行を捨てたときは行数を知らせる。"""
    master, stream = _open_pty()

    async def _approve(tool_name, args):
        return True

    try:
        os.write(master, "\n捨てられる行\n\n".encode("utf-8"))
        wrapped = ext_cli._with_stdin_drain(_approve, stream)
        assert await wrapped("writeFile", {}) is True
    finally:
        stream.close()
        os.close(master)
    assert "破棄しました" in capsys.readouterr().err


def test_format_received_reports_lines_and_chars() -> None:
    """受付ログ: 1 行なら文字数だけ、複数行なら行数も出す。"""
    assert ext_cli._format_received("迷路を書いて。") == "[受付: 7 文字]"
    assert ext_cli._format_received("1 行目\n2 行目") == "[受付: 2 行 / 9 文字]"


class _FakeTty(io.StringIO):
    """tty のふりをする stdout (スピナーは非 tty では何も書かない)。"""

    def isatty(self) -> bool:
        return True


@pytest.mark.asyncio
async def test_spinner_draws_then_clears_its_line(monkeypatch) -> None:
    """スピナーは処理中を描き、止めるときに自分の行を消す。"""
    fake = _FakeTty()
    monkeypatch.setattr(sys, "stdout", fake)
    spinner = ext_cli._Spinner()
    spinner.start()
    await asyncio.sleep(ext_cli.SPINNER_INTERVAL_SECONDS * 2)
    spinner.stop()
    drawn = fake.getvalue()
    assert "processing..." in drawn
    assert drawn.endswith(ext_cli._CLEAR_LINE)  # 行を消して終わる
    # 止めたあとは 1 文字も書かない (LLM の出力を汚さない)
    await asyncio.sleep(ext_cli.SPINNER_INTERVAL_SECONDS * 2)
    assert fake.getvalue() == drawn


@pytest.mark.asyncio
async def test_spinner_is_silent_when_stdout_is_not_a_tty(monkeypatch) -> None:
    """パイプ / CI では制御文字を混ぜない。"""
    fake = io.StringIO()  # isatty() は False
    monkeypatch.setattr(sys, "stdout", fake)
    spinner = ext_cli._Spinner()
    spinner.start()
    await asyncio.sleep(ext_cli.SPINNER_INTERVAL_SECONDS * 2)
    spinner.stop()
    assert fake.getvalue() == ""


@pytest.mark.asyncio
async def test_on_text_stops_spinner_before_writing(monkeypatch) -> None:
    """最初の応答が届いた時点でスピナーは消え、以降テキストだけが流れる。"""
    fake = _FakeTty()
    monkeypatch.setattr(sys, "stdout", fake)
    spinner = ext_cli._Spinner()
    spinner.start()
    await asyncio.sleep(ext_cli.SPINNER_INTERVAL_SECONDS * 2)
    ext_cli._make_on_text(spinner)("こんにちは")
    assert fake.getvalue().endswith(ext_cli._CLEAR_LINE + "こんにちは")
    await asyncio.sleep(ext_cli.SPINNER_INTERVAL_SECONDS * 2)
    assert fake.getvalue().endswith("こんにちは")  # 上書きされない


@pytest.mark.asyncio
async def test_spinner_hooks_pause_before_tool_and_resume_after(monkeypatch) -> None:
    """ツールの出力 (承認プロンプト) の前で止まり、実行後に再開する。"""
    fake = _FakeTty()
    monkeypatch.setattr(sys, "stdout", fake)
    spinner = ext_cli._Spinner()
    spinner.start()
    await asyncio.sleep(ext_cli.SPINNER_INTERVAL_SECONDS * 2)

    decision = await ext_cli._spinner_pause_hook(spinner)("writeFile", {})
    assert decision.allow is True  # UX のフックが実行をブロックしないこと
    paused = fake.getvalue()
    await asyncio.sleep(ext_cli.SPINNER_INTERVAL_SECONDS * 2)
    assert fake.getvalue() == paused  # 承認プロンプト中は静か

    await ext_cli._spinner_resume_hook(spinner)("writeFile", {}, "ok")
    await asyncio.sleep(ext_cli.SPINNER_INTERVAL_SECONDS * 2)
    assert fake.getvalue() != paused  # 次の LLM 待ちで再開
    spinner.stop()


def _make_state(mode: str):
    from takapy_code.ext.agent import ExtAgent, ExtAgentConfig

    class _NullModel:
        async def do_generate(self, params):  # pragma: no cover - 呼ばれない
            raise AssertionError("モデルは呼ばれない")

    agent = ExtAgent(
        ExtAgentConfig(name="t", instructions="sys", model=_NullModel(), tools=[])
    )
    return ext_cli.ReplState(mode=mode, messages=None, agent=agent)


def test_apply_mode_wraps_only_default_mode() -> None:
    """stdin を読むのは default の承認だけ。yolo / plan は素通しにする。

    包んでしまうと、実行中に先打ちした次のプロンプトまで破棄されてしまう。
    """
    from takapy_code.core.approval import always_approve, request_approval

    yolo = _make_state("yolo")
    ext_cli._apply_mode(yolo)
    assert yolo.agent.approval_func is always_approve

    default = _make_state("default")
    ext_cli._apply_mode(default)
    assert default.agent.approval_func is not request_approval  # ドレイン付き


@pytest.mark.asyncio
async def test_run_turn_cancellable_survives_sigint(monkeypatch) -> None:
    """ターン実行中に SIGINT が届いても _run_turn_cancellable は例外を伝播せず
    正常終了する (= REPL ループが継続できる) ことを確認する。

    実際の Ctrl+C は SIGINT シグナルとして配送される。asyncio のイベントループに
    フックした signal handler がターンの Task だけを cancel する経路を、
    signal.raise_signal で本物の SIGINT を発生させて検証する。
    """
    import signal

    started = asyncio.Event()

    async def _hanging_run_turn(state, line, no_stream):
        started.set()
        await asyncio.sleep(10)  # 外部から cancel されるまで戻らない

    monkeypatch.setattr(ext_cli, "_run_turn", _hanging_run_turn)

    loop = asyncio.get_running_loop()
    driver_task = asyncio.ensure_future(
        ext_cli._run_turn_cancellable(loop, state=None, line="hi", no_stream=False)
    )
    await started.wait()

    signal.raise_signal(signal.SIGINT)

    # 例外を漏らさず戻ってくること (= REPL が生存できること) を確認する。
    await asyncio.wait_for(driver_task, timeout=2)
    assert driver_task.exception() is None
