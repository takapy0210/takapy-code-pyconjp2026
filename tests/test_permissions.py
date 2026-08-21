"""tests/test_permissions.py — パーミッションモードの純粋関数検証。"""
from __future__ import annotations

import pytest

from takapy_code.core.approval import always_approve, request_approval
from takapy_code.ext.permissions import denial_message, make_approval_func


def test_default_mode_returns_interactive_approval() -> None:
    assert make_approval_func("default") is request_approval


def test_yolo_mode_returns_always_approve() -> None:
    assert make_approval_func("yolo") is always_approve


@pytest.mark.asyncio
async def test_plan_mode_denies_everything() -> None:
    func = make_approval_func("plan")
    assert await func("writeFile", {"path": "x"}) is False


def test_unknown_mode_raises() -> None:
    with pytest.raises(ValueError):
        make_approval_func("bogus")


def test_denial_message_plan_mode() -> None:
    msg = denial_message("plan")
    assert "plan モード" in msg and "計画" in msg


def test_denial_message_default_matches_core_wording() -> None:
    assert "キャンセル" in denial_message("default")
