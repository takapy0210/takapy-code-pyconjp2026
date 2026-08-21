"""takapy_code/ext/mcp/bridge.py — MCP ツール → takapy_code Tool 変換。

MCP サーバのツールを既存の統一 Tool 型に変換することで、承認・
フック・execute_tool のエラー処理にそのまま乗せる。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from ...types import Tool
from .client import MCPClient


def _make_tool(client: MCPClient, spec: dict) -> Tool:
    tool_name = spec["name"]

    async def _execute(args: Dict[str, Any]) -> str:
        return await client.call_tool(tool_name, args)

    return Tool(
        name=f"mcp__{client.name}__{tool_name}",
        description=spec.get("description", ""),
        parameters=spec.get("inputSchema", {"type": "object", "properties": {}}),
        execute=_execute,
        needs_approval=True,  # 外部プロセス実行なので必ず承認に乗せる
    )


async def load_mcp_tools(config_path: Path) -> Tuple[List[Tool], List[MCPClient]]:
    """Claude Code 互換の mcp.json を読み、全サーバに接続してツール化する。

    設定形式:
        {"mcpServers": {"<name>": {"command": "...", "args": ["..."]}}}
    """
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    servers: Dict[str, Any] = config.get("mcpServers", {})

    tools: List[Tool] = []
    clients: List[MCPClient] = []
    try:
        for name, entry in servers.items():
            command = [entry["command"], *entry.get("args", [])]
            client = await MCPClient.connect(name, command)
            clients.append(client)
            for spec in await client.list_tools():
                tools.append(_make_tool(client, spec))
    except Exception:
        for client in clients:
            try:
                await client.close()
            except Exception:
                pass
        raise
    return tools, clients
