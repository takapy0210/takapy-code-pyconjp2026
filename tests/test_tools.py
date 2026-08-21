"""
tests/test_tools.py — ツール層のユニットテスト。

LLM を介さずに 4 つのツールが正しく動くか、サンドボックスが
ワークスペース外アクセスを拒否するかを検証する。
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

import pytest

from takapy_code.tools import (
    edit_file,
    exec_command,
    read_file,
    set_workspace_root,
    write_file,
)
from takapy_code.tools.exec_command import parse_command


@pytest.fixture(autouse=True)
def _temp_workspace(tmp_path: Path):
    """テストごとに workspace を tmp_path に切り替える。"""
    set_workspace_root(tmp_path)
    yield tmp_path


# ---------------------------------------------------------------------------
# readFile
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_read_file_returns_content(_temp_workspace: Path) -> None:
    (_temp_workspace / "hello.txt").write_text("Hello!", encoding="utf-8")
    result = await read_file.execute({"path": "hello.txt"})
    assert result == "Hello!"


@pytest.mark.asyncio
async def test_read_file_raises_on_missing(_temp_workspace: Path) -> None:
    with pytest.raises(FileNotFoundError):
        await read_file.execute({"path": "missing.txt"})


@pytest.mark.asyncio
async def test_read_file_blocks_workspace_escape(_temp_workspace: Path) -> None:
    with pytest.raises(PermissionError):
        await read_file.execute({"path": "../escape.txt"})


# ---------------------------------------------------------------------------
# writeFile
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_write_file_creates_parent_dirs(_temp_workspace: Path) -> None:
    result = await write_file.execute(
        {"path": "a/b/c.txt", "content": "hello"}
    )
    assert "書き込みました" in result
    assert (_temp_workspace / "a" / "b" / "c.txt").read_text("utf-8") == "hello"


@pytest.mark.asyncio
async def test_write_file_blocks_workspace_escape(_temp_workspace: Path) -> None:
    with pytest.raises(PermissionError):
        await write_file.execute(
            {"path": "../../etc/passwd", "content": "pwn"}
        )


# ---------------------------------------------------------------------------
# editFile
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_edit_file_replaces_unique_text(_temp_workspace: Path) -> None:
    (_temp_workspace / "f.txt").write_text("foo bar baz", encoding="utf-8")
    await edit_file.execute(
        {"path": "f.txt", "oldText": "bar", "newText": "qux"}
    )
    assert (_temp_workspace / "f.txt").read_text("utf-8") == "foo qux baz"


@pytest.mark.asyncio
async def test_edit_file_rejects_ambiguous_match(_temp_workspace: Path) -> None:
    (_temp_workspace / "f.txt").write_text("aa aa aa", encoding="utf-8")
    with pytest.raises(ValueError):
        await edit_file.execute(
            {"path": "f.txt", "oldText": "aa", "newText": "bb"}
        )


@pytest.mark.asyncio
async def test_edit_file_rejects_no_match(_temp_workspace: Path) -> None:
    (_temp_workspace / "f.txt").write_text("foo", encoding="utf-8")
    with pytest.raises(ValueError):
        await edit_file.execute(
            {"path": "f.txt", "oldText": "missing", "newText": "x"}
        )


# ---------------------------------------------------------------------------
# parseCommand
# ---------------------------------------------------------------------------


def test_parse_command_handles_quotes() -> None:
    assert parse_command('grep "fix bug" src/') == ["grep", "fix bug", "src/"]
    assert parse_command("echo 'hello world'") == ["echo", "hello world"]


def test_parse_command_handles_escapes() -> None:
    assert parse_command('echo "a\\"b"') == ["echo", 'a"b']


def test_parse_command_rejects_unbalanced_quotes() -> None:
    with pytest.raises(ValueError):
        parse_command('echo "open')


# ---------------------------------------------------------------------------
# execCommand
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_exec_command_rejects_dangerous_chars(_temp_workspace: Path) -> None:
    with pytest.raises(ValueError):
        await exec_command.execute({"command": "ls; rm -rf /"})


@pytest.mark.asyncio
async def test_exec_command_rejects_non_whitelisted(_temp_workspace: Path) -> None:
    with pytest.raises(ValueError):
        await exec_command.execute({"command": "curl http://evil.example"})


@pytest.mark.asyncio
async def test_exec_command_runs_whitelisted(_temp_workspace: Path) -> None:
    # 'echo' はホワイトリストに含まれる
    result = await exec_command.execute({"command": "echo hello"})
    assert "hello" in result


@pytest.mark.asyncio
async def test_exec_command_blocks_path_escape(_temp_workspace: Path) -> None:
    with pytest.raises(PermissionError):
        await exec_command.execute({"command": "cat ../../../etc/passwd"})
