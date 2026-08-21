"""
takapy_code/tools/write_file.py — writeFile ツール。

ステップ:
  1. パス検証 (ワークスペース内)
  2. 親ディレクトリを必要に応じて自動作成
  3. UTF-8 で書き込み (上書き)

書き込みは破壊的操作のため、needs_approval=True を設定。
"""

from __future__ import annotations

from typing import Any, Dict

from ..types import Tool
from .workspace import resolve_in_workspace


async def _execute(args: Dict[str, Any]) -> str:
    path = args.get("path")
    content = args.get("content")
    if not isinstance(path, str) or not path:
        raise ValueError("path は必須です (string)")
    if not isinstance(content, str):
        raise ValueError("content は必須です (string)")

    absolute_path = resolve_in_workspace(path)
    absolute_path.parent.mkdir(parents=True, exist_ok=True)
    absolute_path.write_text(content, encoding="utf-8")

    return f"ファイルを書き込みました: {path}"


write_file: Tool = Tool(
    name="writeFile",
    description=(
        "指定されたパスにファイルを作成または上書きする。"
        "ディレクトリが存在しない場合は自動的に作成される。"
        "既存ファイルを変更したい場合は editFile の利用を検討すること。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "書き込むファイルのパス",
            },
            "content": {
                "type": "string",
                "description": "ファイルに書き込む内容",
            },
        },
        "required": ["path", "content"],
    },
    execute=_execute,
    needs_approval=True,  # ファイル書き込みは承認が必要
)
