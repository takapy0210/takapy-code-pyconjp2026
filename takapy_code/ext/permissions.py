"""takapy_code/ext/permissions.py — パーミッションモード。

plan mode の正体は approval_func の実装 1 つ、が発表の落としどころ。
"""

from __future__ import annotations

from typing import Any, Dict

from ..core.agent import ApprovalFn
from ..core.approval import always_approve, request_approval

PLAN_DENIAL_MESSAGE = (
    "plan モード中のため実行できません。ツールを実行する代わりに、"
    "何をどの順で行うかの計画をテキストで提示してください。"
)
DEFAULT_DENIAL_MESSAGE = (
    "ユーザーによってキャンセルされました。 別の方法を検討してください。"
)


async def _deny_all(tool_name: str, args: Dict[str, Any]) -> bool:
    """plan モード: 承認要求ツールをすべて自動拒否する。"""
    return False


def make_approval_func(mode: str) -> ApprovalFn:
    if mode == "default":
        return request_approval
    if mode == "yolo":
        return always_approve
    if mode == "plan":
        return _deny_all
    raise ValueError(f"未知のパーミッションモード: {mode!r}")


def denial_message(mode: str) -> str:
    """承認拒否時に LLM へ返す文言。plan モードだけ特別扱いする。"""
    return PLAN_DENIAL_MESSAGE if mode == "plan" else DEFAULT_DENIAL_MESSAGE
