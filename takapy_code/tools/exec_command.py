"""
takapy_code/tools/exec_command.py — execCommand ツール。

ワークスペース内で許可された汎用コマンドを安全に実行するツール。
Bash 互換ではなく「安全に実行できるコマンドを許容する」
ことに焦点を当てている (リダイレクトやパイプは対応範囲外)。

防御策の設計:
  - シェルインジェクション   : shell=False + 危険文字の事前検査
  - ホワイトリスト方式       : ALLOWED_COMMANDS 配列
  - ディレクトリトラバーサル : パス引数を WORKSPACE_ROOT で検証
  - 出力サイズ               : MAX_OUTPUT_LENGTH で打ち切り

なお execCommand は破壊性が高いため Agent には needs_approval=True
として登録される。
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

from ..types import Tool
from . import workspace as _workspace
from .workspace import resolve_in_workspace

ALLOWED_COMMANDS = {"bun", "ls", "cat", "grep", "find", "pwd", "mkdir", "node",
                    "npm", "python", "python3", "pip", "pytest", "echo"}
# 出力サイズの上限 (文字数)
MAX_OUTPUT_LENGTH = 2048
# 危険な文字の正規表現 (シェルメタ文字)
DANGEROUS_CHARS = set(";|&`$()<>")


# ---------------------------------------------------------------------------
# parseCommand — 引数文字列の解析
# ---------------------------------------------------------------------------


def parse_command(input_str: str) -> List[str]:
    """ダブルクォート / シングルクォート / エスケープを正しく処理する
    最小限のコマンド分割関数。`grep "fix bug" src/` のような単一の
    文字列でコマンドを返す。
    """
    tokens: List[str] = []
    current: List[str] = []
    quote: Optional[str] = None
    escaped = False

    for ch in input_str:
        # クォート内の処理
        if quote is not None:
            if escaped:
                current.append(ch)
                escaped = False
                continue
            if ch == "\\" and quote == '"':
                escaped = True
                continue
            if ch == quote:
                quote = None
                continue
            current.append(ch)
            continue

        # クォート開始
        if ch == '"' or ch == "'":
            quote = ch
            continue

        # 空白で分割
        if ch.isspace():
            if current:
                tokens.append("".join(current))
                current = []
            continue

        current.append(ch)

    if quote is not None:
        raise ValueError(f"クォートが閉じられていません: {quote}")
    if current:
        tokens.append("".join(current))
    return tokens


# ---------------------------------------------------------------------------
# execCommand 実行関数
# ---------------------------------------------------------------------------


async def _execute(args: Dict[str, Any]) -> str:
    command_str = args.get("command")
    if not isinstance(command_str, str) or not command_str.strip():
        raise ValueError("command は必須です (string)")

    # 1. 危険文字チェック
    if any(ch in DANGEROUS_CHARS for ch in command_str):
        raise ValueError(
            "コマンドに連結・置換文字を含むコマンドは実行できません "
            "(; | & ` $ ( ) などは禁止)"
        )

    # 2. コマンドの解析
    tokens = parse_command(command_str)
    if not tokens:
        raise ValueError("空のコマンドです")
    command_name, *command_args = tokens

    # 3. ホワイトリストチェック
    if command_name not in ALLOWED_COMMANDS:
        raise ValueError(
            f"コマンド '{command_name}' は許可されていません。 "
            f"許可されているコマンド: "
            f"{', '.join(sorted(ALLOWED_COMMANDS))}"
        )

    # 4. パス引数の検証 (ワークスペース外チェック)
    for arg in command_args:
        # ハイフンで始まる引数 (オプション) はスキップ
        if arg.startswith("-"):
            continue
        # 絶対パスや '../' を含む引数はワークスペース内に解決される
        # かをチェックする。失敗したらここで PermissionError。
        if "/" in arg or arg.startswith("."):
            try:
                resolve_in_workspace(arg)
            except PermissionError:
                raise PermissionError(
                    f"アクセス拒否: '{arg}' はワークスペース外です"
                )

    # 5. spawn でコマンドを実行 (shell=False)
    # WORKSPACE_ROOT は set_workspace_root() で動的に書き換わるため、
    # import 時の値を束縛せず呼び出し時に workspace モジュールから参照する。
    proc = await asyncio.create_subprocess_exec(
        command_name,
        *command_args,
        cwd=str(_workspace.WORKSPACE_ROOT),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(), timeout=30.0
        )
    except asyncio.TimeoutError:
        proc.kill()
        raise TimeoutError("コマンド実行がタイムアウトしました (30 秒)")

    stdout = stdout_bytes.decode("utf-8", errors="replace")
    stderr = stderr_bytes.decode("utf-8", errors="replace")

    # 6. 出力サイズの打ち切り
    output_truncated = False
    if len(stdout) > MAX_OUTPUT_LENGTH:
        stdout = stdout[:MAX_OUTPUT_LENGTH]
        output_truncated = True
    if len(stderr) > MAX_OUTPUT_LENGTH:
        stderr = stderr[:MAX_OUTPUT_LENGTH]
        output_truncated = True

    # 7. 結果メッセージの組み立て
    result = ""
    if stdout:
        result += stdout
    if stderr:
        result += ("\n" if result else "") + f"[stderr] {stderr}"
    if output_truncated:
        result += "\n...(出力が長いため省略されました)"
    if proc.returncode and proc.returncode != 0:
        result += f"\n[終了コード: {proc.returncode}]"

    return result or "(出力なし)"


exec_command: Tool = Tool(
    name="execCommand",
    description=(
        "ワークスペース内で許可された汎用コマンドを実行する。"
        f"利用可能: {', '.join(sorted(ALLOWED_COMMANDS))}. "
        "シェルメタ文字 (; | & ` $ () <>) を含むコマンドは実行できない。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "実行するコマンド (例: 'ls -la', 'cat README.md')",
            },
        },
        "required": ["command"],
    },
    execute=_execute,
    needs_approval=True,  # コマンド実行は承認が必要
)
