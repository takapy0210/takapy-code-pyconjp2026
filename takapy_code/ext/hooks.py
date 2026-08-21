"""takapy_code/ext/hooks.py — ツール実行前後のフック (ガードレール)。

承認 = 人間の判断、フック = 機械的な安全装置、という二層構造。
フックは yolo モードでも必ず通る (ExtAgent 側で保証する)。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List


@dataclass
class HookDecision:
    allow: bool
    reason: str = ""


PreToolHook = Callable[[str, Dict[str, Any]], Awaitable[HookDecision]]
PostToolHook = Callable[[str, Dict[str, Any], str], Awaitable[None]]


def block_patterns(patterns: List[str]) -> PreToolHook:
    """引数の文字列値に禁止パターンが含まれるツール呼び出しを拒否する。"""

    async def _hook(tool_name: str, args: Dict[str, Any]) -> HookDecision:
        haystack = " ".join(
            v for v in args.values() if isinstance(v, str)
        )
        for pattern in patterns:
            if pattern in haystack:
                return HookDecision(
                    allow=False,
                    reason=(
                        f"禁止パターン {pattern!r} が含まれるため "
                        f"{tool_name} の実行をブロックしました"
                    ),
                )
        return HookDecision(allow=True)

    return _hook


def audit_log(path: Path) -> PostToolHook:
    """全ツール実行を JSONL で記録する post フック。"""

    async def _hook(tool_name: str, args: Dict[str, Any], result: str) -> None:
        record = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "tool": tool_name,
            "args": args,
            "result_chars": len(result),
        }
        with Path(path).open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return _hook
