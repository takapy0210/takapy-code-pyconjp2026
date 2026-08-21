"""tests/fake_mcp_server.py — テスト用フェイク MCP サーバ (純 stdlib)。

改行区切り JSON-RPC 2.0 over stdio。MCP サーバは約 60 行で書ける、
という発表のボーナス材料も兼ねる。
"""
import json
import sys

TOOLS = [
    {
        "name": "echo",
        "description": "text をそのまま返す",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    },
    {
        "name": "crash",
        "description": "サーバを即座に落とす (テスト用)",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _reply(req_id, result):
    sys.stdout.write(
        json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}) + "\n"
    )
    sys.stdout.flush()


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        method = msg.get("method", "")
        req_id = msg.get("id")
        if method == "initialize":
            _reply(req_id, {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake-mcp-server", "version": "0.1"},
            })
        elif method == "notifications/initialized":
            continue  # 通知には応答しない
        elif method == "tools/list":
            _reply(req_id, {"tools": TOOLS})
        elif method == "tools/call":
            name = msg["params"]["name"]
            args = msg["params"].get("arguments", {})
            if name == "crash":
                sys.exit(1)
            if name == "echo":
                _reply(req_id, {
                    "content": [{"type": "text", "text": args.get("text", "")}]
                })
            else:
                _reply(req_id, {
                    "content": [{"type": "text", "text": f"unknown tool: {name}"}],
                    "isError": True,
                })


if __name__ == "__main__":
    main()
