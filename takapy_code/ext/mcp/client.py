"""takapy_code/ext/mcp/client.py — JSON-RPC over stdio の MCP クライアント。

MCP は魔法ではない。改行区切り JSON-RPC 2.0 を stdio 越しに話す
だけのプロトコルであり、stdlib (asyncio + json) だけで実装できる。

パターン: サブプロセス spawn + 常駐読み取りタスク + request id で
Future を解決する古典的な非同期 RPC。
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

PROTOCOL_VERSION = "2025-06-18"


class MCPClient:
    def __init__(self, name: str, process: asyncio.subprocess.Process) -> None:
        self.name = name
        self._process = process
        self._next_id = 0
        self._pending: Dict[int, asyncio.Future] = {}
        self._reader_task: Optional[asyncio.Task] = None

    # -- 接続 ---------------------------------------------------------------

    @classmethod
    async def connect(cls, name: str, command: List[str]) -> "MCPClient":
        process = await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        client = cls(name, process)
        client._reader_task = asyncio.create_task(client._read_loop())
        # initialize ハンドシェイク
        await client._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "takapy-code-ext", "version": "0.1"},
            },
        )
        await client._notify("notifications/initialized", {})
        return client

    # -- JSON-RPC 下回り ----------------------------------------------------

    async def _read_loop(self) -> None:
        """常駐タスク: stdout を 1 行ずつ読み、id で Future を解決する。"""
        assert self._process.stdout is not None
        while True:
            line = await self._process.stdout.readline()
            if not line:  # EOF = サーバ終了
                break
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            future = self._pending.pop(msg.get("id"), None)
            if future is not None and not future.done():
                if "error" in msg:
                    future.set_exception(
                        RuntimeError(str(msg["error"].get("message", msg["error"])))
                    )
                else:
                    future.set_result(msg.get("result"))
        # サーバが死んだら未解決の Future をすべてエラーで解放する
        for future in self._pending.values():
            if not future.done():
                future.set_exception(
                    RuntimeError(f"MCP サーバ {self.name} が終了しました")
                )
        self._pending.clear()

    def _write(self, payload: Dict[str, Any]) -> None:
        assert self._process.stdin is not None
        self._process.stdin.write(
            (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        )

    async def _request(
        self, method: str, params: Dict[str, Any], timeout: float = 30.0
    ) -> Any:
        self._next_id += 1
        req_id = self._next_id
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[req_id] = future
        self._write(
            {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        )
        await self._process.stdin.drain()
        try:
            return await asyncio.wait_for(future, timeout)
        finally:
            self._pending.pop(req_id, None)

    async def _notify(self, method: str, params: Dict[str, Any]) -> None:
        self._write({"jsonrpc": "2.0", "method": method, "params": params})
        await self._process.stdin.drain()

    # -- 公開 API -----------------------------------------------------------

    async def list_tools(self) -> List[dict]:
        result = await self._request("tools/list", {})
        return list(result.get("tools", []))

    async def call_tool(
        self, name: str, args: dict, timeout: float = 30.0
    ) -> str:
        """ツールを呼び、結果テキストを返す。

        サーバのクラッシュ / タイムアウトは例外にせずエラー文字列を
        返す → LLM が既存の execute_tool パターンで自律回復できる。
        """
        try:
            result = await self._request(
                "tools/call", {"name": name, "arguments": args}, timeout=timeout
            )
        except asyncio.TimeoutError:
            return f"エラー: MCP ツール {name} がタイムアウトしました ({timeout}s)"
        except Exception as exc:
            return f"エラー: MCP サーバ {self.name} の呼び出しに失敗しました: {exc}"

        texts = [
            block.get("text", "")
            for block in result.get("content", [])
            if block.get("type") == "text"
        ]
        text = "\n".join(texts)
        if result.get("isError"):
            return f"エラー: {text}"
        return text

    async def close(self) -> None:
        if self._reader_task is not None:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except (asyncio.CancelledError, Exception):
                pass
        if self._process.returncode is None:
            self._process.terminate()
            try:
                await asyncio.wait_for(self._process.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                self._process.kill()
                await self._process.wait()
