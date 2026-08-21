"""takapy_code/ext/cli.py — 拡張 CLI (REPL + ワンショット)。

  python -m takapy_code.ext "..."   # ワンショット (ストリーミング付き)
  python -m takapy_code.ext         # REPL モード
"""

from __future__ import annotations

import argparse
import asyncio
import select
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TextIO

from dotenv import load_dotenv

from ..cli import DEFAULT_INSTRUCTIONS
from ..core.agent import ApprovalFn
from ..tools import all_tools, set_workspace_root
from ..types import Message
from .agent import ExtAgent, ExtAgentConfig
from .compaction import CompactionConfig, compact
from .hooks import HookDecision, PostToolHook, PreToolHook
from .mcp.bridge import load_mcp_tools
from .mcp.client import MCPClient
from .permissions import make_approval_func
from .skills import load_skills
from .streaming import create_streaming_model_from_env
from .subagent import create_task_tool


def _parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="takapy-code-ext",
        description="takapy-code PyCon 拡張版 — ストリーミング REPL エージェント",
    )
    parser.add_argument("task", nargs="?", help="省略時は REPL モード")
    parser.add_argument("--workspace", default=str(Path.cwd() / "workspace"))
    parser.add_argument(
        "--provider", choices=["anthropic", "openai", "google"]
    )
    parser.add_argument("--model")
    parser.add_argument("--api-key")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--mode",
        choices=["default", "plan", "yolo"],
        default="default",
        help="パーミッションモード",
    )
    parser.add_argument(
        "--yolo",
        action="store_const",
        const="yolo",
        dest="mode",
        help="--mode yolo の後方互換エイリアス",
    )
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument("--instructions", default=DEFAULT_INSTRUCTIONS)
    parser.add_argument(
        "--context-limit",
        type=int,
        default=None,
        help="コンテキスト圧縮を有効化し、上限トークン数を指定する",
    )
    parser.add_argument(
        "--mcp-config", default=None, help="Claude Code 互換 mcp.json のパス"
    )
    return parser.parse_args(argv)


@dataclass
class ReplState:
    mode: str
    messages: Optional[List[Message]]
    agent: ExtAgent
    workspace: Optional[Path] = None
    spinner: Optional["_Spinner"] = None


def handle_slash_command(line: str, state: ReplState) -> Optional[str]:
    """スラッシュコマンドを処理し、表示文字列を返す。非コマンドなら None。"""
    if not line.startswith("/"):
        return None
    cmd, _, arg = line.partition(" ")
    if cmd == "/quit":
        raise SystemExit(0)
    if cmd == "/mode":
        if arg not in ("default", "plan", "yolo"):
            return "使い方: /mode {default|plan|yolo}"
        state.mode = arg
        _apply_mode(state)
        return f"モードを {arg} に変更しました"
    if cmd == "/tools":
        return "\n".join(f"- {t.name}" for t in state.agent.tools)
    if cmd == "/compact":
        return "__compact__"  # REPL ループ側で手動圧縮を実行する合図
    name = cmd[1:]
    if state.workspace is not None:
        skills = load_skills(state.workspace)
        if name in skills:
            return f"__skill__:{skills[name]}\n\n{arg}"
    return f"不明なコマンド: {cmd} (/quit /mode /tools /compact、または workspace/.takapy/skills/*.md のスキル名)"


def _apply_mode(state: ReplState) -> None:
    state.agent.permission_mode = state.mode
    approval_func = make_approval_func(state.mode)
    if state.mode == "default":
        # 承認プロンプトが stdin を読むのは default モードだけ。
        # yolo / plan で包むと、実行中に先打ちした次のプロンプトまで捨ててしまう。
        approval_func = _with_stdin_drain(approval_func, sys.stdin)
    state.agent.approval_func = approval_func


def _build_model(args: argparse.Namespace):
    """コアの cli._build_model と同じ「環境変数一時上書き→factory 委譲」方式。"""
    import os

    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider
    if args.model:
        os.environ["LLM_MODEL"] = args.model
    if args.api_key:
        os.environ["LLM_API_KEY"] = args.api_key
    try:
        return create_streaming_model_from_env()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


# スピナーの 1 コマあたりの表示時間。
SPINNER_INTERVAL_SECONDS = 0.12
# 自分が書いた 1 行だけを消すエスケープ (行頭に戻る → 行を消す)。
_CLEAR_LINE = "\r\033[2K"


class _Spinner:
    """LLM を待っている間だけ「処理中」を 1 行で示すスピナー。

    自分が書いた行は自分で消してから止まる (他の出力と行を共有しない) のが
    要点。tty でないとき (パイプ / CI) は何も書かない。
    """

    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, label: str = "processing") -> None:
        self._label = label
        self._task: Optional[asyncio.Task] = None
        self._started_at = 0.0

    def start(self) -> None:
        """回し始める (すでに回っている / 非 tty なら何もしない)。"""
        if self._task is not None or not sys.stdout.isatty():
            return
        self._started_at = time.monotonic()
        self._task = asyncio.ensure_future(self._animate())

    def stop(self) -> None:
        """止めて行を消す。何度呼んでも安全 (出力の直前に毎回呼ぶ)。"""
        if self._task is None:
            return
        self._task.cancel()
        self._task = None
        sys.stdout.write(_CLEAR_LINE)
        sys.stdout.flush()

    async def _animate(self) -> None:
        frame = 0
        try:
            while True:
                elapsed = time.monotonic() - self._started_at
                sys.stdout.write(
                    f"{_CLEAR_LINE}{self.FRAMES[frame % len(self.FRAMES)]} "
                    f"{self._label}... ({elapsed:.0f}s)"
                )
                sys.stdout.flush()
                frame += 1
                await asyncio.sleep(SPINNER_INTERVAL_SECONDS)
        except asyncio.CancelledError:
            pass  # 行の消去は stop() 側で済んでいる


def _spinner_pause_hook(spinner: _Spinner) -> PreToolHook:
    """ツールの出力 (承認プロンプト等) の前にスピナーを止める pre フック。"""

    async def _hook(tool_name: str, args: Dict[str, Any]) -> HookDecision:
        spinner.stop()
        return HookDecision(allow=True)

    return _hook


def _spinner_resume_hook(spinner: _Spinner) -> PostToolHook:
    """ツール実行後、次の LLM 呼び出しを待つ間スピナーを再開する post フック。"""

    async def _hook(tool_name: str, args: Dict[str, Any], result: str) -> None:
        spinner.start()

    return _hook


def _make_on_text(spinner: Optional[_Spinner] = None) -> Callable[[str], None]:
    def _on_text(text: str) -> None:
        if spinner is not None:
            spinner.stop()  # 応答が届き始めたらスピナーは役目を終える
        sys.stdout.write(text)
        sys.stdout.flush()

    return _on_text


async def _run_turn(state: ReplState, task: str, no_stream: bool) -> None:
    spinner = state.spinner
    on_text = None if no_stream else _make_on_text(spinner)
    try:
        if spinner is not None:
            spinner.start()
        result = await state.agent.generate(
            task, messages=state.messages, on_text=on_text
        )
    finally:
        if spinner is not None:
            spinner.stop()  # 中断・例外でも行を残さない
    state.messages = result["messages"]
    if no_stream:
        sys.stdout.write(result["text"])
    sys.stdout.write("\n")
    sys.stdout.flush()


# 貼り付けの続きの行を待つ時間。人間のタイプ間隔より十分短く、
# 端末に届いている続きの行を取り切るには十分長い値。
PASTE_IDLE_SECONDS = 0.05


def _has_pending_input(stream: TextIO, timeout: float) -> bool:
    """stream に timeout 秒以内で読める行が届いているかを返す。"""
    try:
        if not stream.isatty():
            # パイプ入力では次の行が Python 側のバッファに入っていることがあり
            # select では判定できない。スクリプト実行の挙動は変えない。
            return False
        fileno = stream.fileno()
    except (AttributeError, OSError, ValueError):
        return False
    try:
        ready, _, _ = select.select([fileno], [], [], timeout)
    except (OSError, ValueError):
        return False
    return bool(ready)


def _read_prompt(stream: TextIO) -> str:
    """1 行読み、貼り付けで続けて届いた行があれば 1 つのプロンプトにまとめる。

    端末 (canonical モード) は 1 回の read で 1 行しか返さないため、素朴に
    readline() すると複数行の貼り付けは 2 行目以降が端末のキューに残り、
    次の readline() — 多くは承認プロンプトの y/n — に食われてしまう。
    貼り付けなら続きの行が即座に届いているので、短い待ち時間で取り切る。
    """
    first = stream.readline()
    if not first:  # EOF
        return ""
    lines = [first]
    while _has_pending_input(stream, PASTE_IDLE_SECONDS):
        following = stream.readline()
        if not following:
            break
        lines.append(following)
    return "".join(lines)


def _format_received(prompt: str) -> str:
    """受け付けたプロンプトの規模を 1 行で返す。

    貼り付けは Enter を待たずに確定する (続きの行が届かなくなった時点で送信) ため、
    「どこまでが 1 ターンとして受け付けられたか」を毎回表示して分かるようにする。
    """
    lines = prompt.splitlines()
    if len(lines) <= 1:
        return f"[受付: {len(prompt)} 文字]"
    return f"[受付: {len(lines)} 行 / {len(prompt)} 文字]"


def _with_stdin_drain(approval_func: ApprovalFn, stream: TextIO) -> ApprovalFn:
    """承認プロンプトの前に、取りこぼした入力行を捨てる approval_func を返す。

    _read_prompt で取り切れなかった行が残っていると「y ではない入力」として
    読まれ、ユーザーが何もしていないのにツールが自動キャンセルされる。
    """

    async def _approve(tool_name: str, args: Dict[str, Any]) -> bool:
        discarded: List[str] = []
        while _has_pending_input(stream, PASTE_IDLE_SECONDS):
            following = stream.readline()
            if not following:
                break
            discarded.append(following)
        # 貼り付け直後に押した Enter などの空行は黙って捨てる。
        # 中身のある行を捨てたときだけ、失われた入力として知らせる。
        meaningful = [text for text in discarded if text.strip()]
        if meaningful:
            sys.stderr.write(
                f"\n[承認待ちでない入力 {len(meaningful)} 行を破棄しました]\n"
            )
        return await approval_func(tool_name, args)

    return _approve


async def _repl(state: ReplState, args: argparse.Namespace) -> int:
    loop = asyncio.get_running_loop()
    sys.stdout.write("takapy-code ext REPL (/quit で終了)\n")
    while True:
        sys.stdout.write("> ")
        sys.stdout.flush()
        line = await loop.run_in_executor(None, _read_prompt, sys.stdin)
        if not line:  # EOF
            return 0
        line = line.strip()
        if not line:
            continue
        sys.stdout.write(_format_received(line) + "\n")
        sys.stdout.flush()
        shown = handle_slash_command(line, state)
        if shown == "__compact__":
            if state.messages is None:
                sys.stdout.write("履歴がまだありません\n")
                continue
            before = len(state.messages)
            state.messages = await compact(
                state.agent.model,
                state.messages,
                state.agent.compaction or CompactionConfig(),
            )
            sys.stdout.write(f"圧縮: {before} → {len(state.messages)} メッセージ\n")
            continue
        if shown is not None and shown.startswith("__skill__:"):
            prompt = shown[len("__skill__:") :]
            await _run_turn_cancellable(loop, state, prompt, args.no_stream)
            continue
        if shown is not None:
            sys.stdout.write(shown + "\n")
            continue
        await _run_turn_cancellable(loop, state, line, args.no_stream)


async def _run_turn_cancellable(
    loop: asyncio.AbstractEventLoop, state: ReplState, line: str, no_stream: bool
) -> None:
    """ターンを Task として実行し、その間だけ SIGINT でキャンセルできるようにする。

    Ctrl+C はイベントループ内部で処理されるため、`await _run_turn(...)` を
    素朴に try/except KeyboardInterrupt で囲んでも捕まらないことがある
    (asyncio.run の外側まで伝播してセッション全体が落ちる)。
    そのため SIGINT を一時的にフックし、ターンの Task だけを cancel する。
    """
    task = asyncio.ensure_future(_run_turn(state, line, no_stream))

    def _on_sigint(*_args: object) -> None:
        task.cancel()

    handler_installed = False
    used_fallback = False
    previous_handler = None
    try:
        loop.add_signal_handler(signal.SIGINT, _on_sigint)
        handler_installed = True
    except (NotImplementedError, RuntimeError):
        # add_signal_handler が使えないプラットフォーム (Windows 等) では
        # signal.signal にフォールバックする。
        try:
            previous_handler = signal.signal(
                signal.SIGINT, lambda *_: task.cancel()
            )
            handler_installed = True
            used_fallback = True
        except (ValueError, OSError):
            handler_installed = False

    try:
        await task
    except asyncio.CancelledError:
        sys.stderr.write("\n[ターンを中断しました]\n")
    except KeyboardInterrupt:
        sys.stderr.write("\n[ターンを中断しました]\n")
    except Exception as exc:  # ターン失敗でもセッションは継続
        sys.stderr.write(f"\nエラー: {exc}\n")
    finally:
        if handler_installed:
            if used_fallback:
                try:
                    signal.signal(signal.SIGINT, previous_handler)
                except (ValueError, OSError):
                    pass
            else:
                try:
                    loop.remove_signal_handler(signal.SIGINT)
                except (NotImplementedError, RuntimeError):
                    pass


async def _run(args: argparse.Namespace) -> int:
    workspace = Path(args.workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    set_workspace_root(workspace)

    model = _build_model(args)
    spinner = _Spinner()
    tools = list(all_tools) + [create_task_tool(model)]
    mcp_clients: List[MCPClient] = []
    if args.mcp_config:
        mcp_tools, mcp_clients = await load_mcp_tools(Path(args.mcp_config))
        tools.extend(mcp_tools)
        sys.stdout.write(f"# MCP: {len(mcp_tools)} ツールを読み込みました\n")
    try:
        agent = ExtAgent(
            ExtAgentConfig(
                name="takapy-code-ext",
                instructions=args.instructions,
                model=model,
                tools=tools,
                max_steps=args.max_steps,
                verbose=args.verbose,
                permission_mode=args.mode,
                pre_tool_hooks=[_spinner_pause_hook(spinner)],
                post_tool_hooks=[_spinner_resume_hook(spinner)],
                compaction=(
                    CompactionConfig(context_limit=args.context_limit)
                    if args.context_limit
                    else CompactionConfig()
                ),
            )
        )
        state = ReplState(
            mode=args.mode,
            messages=None,
            agent=agent,
            workspace=workspace,
            spinner=spinner,
        )
        _apply_mode(state)

        if args.task:
            await _run_turn(state, args.task, args.no_stream)
            return 0
        return await _repl(state, args)
    finally:
        # 終了時に接続中の MCPClient を close する
        for client in mcp_clients:
            await client.close()


def main(argv: Optional[list] = None) -> int:
    load_dotenv(override=False)
    args = _parse_args(argv)
    try:
        return asyncio.run(_run(args))
    except KeyboardInterrupt:
        sys.stderr.write("\n[中断されました]\n")
        return 130
