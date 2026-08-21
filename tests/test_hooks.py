"""tests/test_hooks.py — フック (ガードレール) の純粋関数検証。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from takapy_code.ext.hooks import HookDecision, audit_log, block_patterns


@pytest.mark.asyncio
async def test_block_patterns_denies_matching_command() -> None:
    hook = block_patterns(["rm", "sudo"])
    decision = await hook("execCommand", {"command": "rm -rf /tmp/x"})
    assert decision.allow is False
    assert "rm" in decision.reason


@pytest.mark.asyncio
async def test_block_patterns_allows_clean_command() -> None:
    hook = block_patterns(["rm"])
    decision = await hook("execCommand", {"command": "python main.py"})
    assert decision.allow is True


@pytest.mark.asyncio
async def test_block_patterns_checks_all_string_args() -> None:
    """execCommand 以外のツールでも文字列引数にパターンがあれば拒否。"""
    hook = block_patterns(["secrets"])
    decision = await hook("readFile", {"path": "config/secrets.env"})
    assert decision.allow is False


@pytest.mark.asyncio
async def test_audit_log_appends_jsonl(tmp_path: Path) -> None:
    log_path = tmp_path / "audit.jsonl"
    hook = audit_log(log_path)
    await hook("readFile", {"path": "a.txt"}, "content...")
    await hook("execCommand", {"command": "pytest"}, "ok")
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["tool"] == "readFile"
    assert first["args"] == {"path": "a.txt"}
    assert "timestamp" in first
