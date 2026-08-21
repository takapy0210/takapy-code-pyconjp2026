"""tests/test_mcp.py — fake_mcp_server をサブプロセス起動して JSON-RPC 往復。

ネットワーク・実 API 不要でオフライン完結する。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from takapy_code.ext.mcp.client import MCPClient

FAKE_SERVER = [sys.executable, str(Path(__file__).parent / "fake_mcp_server.py")]

import json as _json

from takapy_code.ext.mcp.bridge import load_mcp_tools


@pytest.mark.asyncio
async def test_mcp_client_connect_and_list_tools() -> None:
    client = await MCPClient.connect("fake", FAKE_SERVER)
    try:
        tools = await client.list_tools()
        names = [t["name"] for t in tools]
        assert "echo" in names
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_mcp_client_call_tool_roundtrip() -> None:
    client = await MCPClient.connect("fake", FAKE_SERVER)
    try:
        result = await client.call_tool("echo", {"text": "hello mcp"})
        assert result == "hello mcp"
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_mcp_client_returns_error_string_on_crash() -> None:
    """サーバがクラッシュしても例外ではなくエラー文字列が返る。"""
    client = await MCPClient.connect("fake", FAKE_SERVER)
    try:
        result = await client.call_tool("crash", {}, timeout=3.0)
        assert "エラー" in result
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_mcp_client_timeout_returns_error_string() -> None:
    client = await MCPClient.connect("fake", FAKE_SERVER)
    try:
        # fake server は sleep ツールを持たないが、timeout を極小にして
        # 応答前にタイムアウトさせるのは不安定なので、代わりに
        # クラッシュ済みプロセスへの呼び出しで待ちが発生する経路を使う
        await client.call_tool("crash", {}, timeout=3.0)
        result = await client.call_tool("echo", {"text": "x"}, timeout=1.0)
        assert "エラー" in result
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_load_mcp_tools_converts_to_takapy_code_tools(tmp_path) -> None:
    config = tmp_path / "mcp.json"
    config.write_text(
        _json.dumps(
            {
                "mcpServers": {
                    "fake": {
                        "command": sys.executable,
                        "args": [str(Path(__file__).parent / "fake_mcp_server.py")],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    tools, clients = await load_mcp_tools(config)
    try:
        names = [t.name for t in tools]
        assert "mcp__fake__echo" in names
        echo = next(t for t in tools if t.name == "mcp__fake__echo")
        # MCP ツールは既存の承認機構にそのまま乗る
        assert echo.needs_approval is True
        result = await echo.execute({"text": "bridged"})
        assert result == "bridged"
    finally:
        for c in clients:
            await c.close()


@pytest.mark.asyncio
async def test_load_mcp_tools_closes_earlier_clients_on_later_failure(
    tmp_path, monkeypatch
) -> None:
    """後続サーバの接続失敗時、先に繋いだクライアントを close してから例外を送出する。"""
    config = tmp_path / "mcp.json"
    config.write_text(
        _json.dumps(
            {
                "mcpServers": {
                    "fake": {
                        "command": sys.executable,
                        "args": [str(Path(__file__).parent / "fake_mcp_server.py")],
                    },
                    "broken": {
                        "command": "this-command-does-not-exist-anywhere",
                        "args": [],
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    close_calls = []
    original_close = MCPClient.close

    async def _tracking_close(self):
        close_calls.append(self.name)
        await original_close(self)

    monkeypatch.setattr(MCPClient, "close", _tracking_close)

    with pytest.raises(Exception):
        await load_mcp_tools(config)

    assert close_calls == ["fake"]
