"""
takapy_code/core/approval.py — 承認プロンプト。

標準入力からユーザーの y/n 入力を受け取り、許可された場合のみ
ツールを実行する。それ以外はキャンセルされて 'False' を返す。
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any, Dict


async def request_approval(tool_name: str, args: Dict[str, Any]) -> bool:
    """対話的にツール実行の承認を求める。

    True が返れば実行 OK、False が返れば実行は中止される。
    """
    # ツール情報を表示
    sys.stdout.write("\n--- 承認が必要です ---\n")
    sys.stdout.write(f"ツール: {tool_name}\n")
    sys.stdout.write(
        f"引数: {json.dumps(args, ensure_ascii=False, indent=2)}\n"
    )
    sys.stdout.write("このツールを実行しますか? (y/n): ")
    sys.stdout.flush()

    # 標準入力は同期 API なので別スレッドで待つ
    loop = asyncio.get_running_loop()
    answer = await loop.run_in_executor(None, sys.stdin.readline)
    answer = (answer or "").strip().lower()

    if answer.startswith("y"):
        sys.stdout.write("承認されました。実行します ...\n")
        sys.stdout.flush()
        return True

    sys.stdout.write("キャンセルされました。\n")
    sys.stdout.flush()
    return False


async def always_approve(tool_name: str, args: Dict[str, Any]) -> bool:
    """承認をすべて自動許可する (CI/CD 環境向け / --yolo モード)。"""
    return True
