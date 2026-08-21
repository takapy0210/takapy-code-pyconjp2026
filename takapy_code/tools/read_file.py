"""
takapy_code/tools/read_file.py — readFile ツール。

ステップ:
  1. 相対パスを絶対パスに変換 (path.resolve)
  2. ワークスペース内かチェック (ディレクトリトラバーサル対策)
  3. シンボリックリンクは解決済み (resolve() が strict=True で実体を返す)
  4. ファイル存在と種別を確認 (サイズ上限 100KB)
  5. UTF-8 で読み込む
"""

from __future__ import annotations

from typing import Any, Dict

from ..types import Tool
from .workspace import resolve_in_workspace

# 100KB のサイズ制限 (LLM のコンテキストウィンドウを守るため)
MAX_FILE_SIZE = 100 * 1024


async def _execute(args: Dict[str, Any]) -> str:
    path = args.get("path")
    if not isinstance(path, str) or not path:
        raise ValueError("path は必須です (string)")

    absolute_path = resolve_in_workspace(path)

    if not absolute_path.exists():
        raise FileNotFoundError(f"ファイルが見つかりません: {path}")
    if not absolute_path.is_file():
        raise IsADirectoryError(
            f"ファイルではなくディレクトリです: {path}"
        )
    size = absolute_path.stat().st_size
    if size > MAX_FILE_SIZE:
        raise ValueError(
            f"ファイルが大きすぎます ({size:,} bytes)。 "
            f"100KB 以下のファイルのみ読み込めます。 "
            "より具体的な範囲を指定してください。"
        )

    return absolute_path.read_text(encoding="utf-8")


read_file: Tool = Tool(
    name="readFile",
    description=(
        "ワークスペース内の指定されたパスのファイル内容を文字列として "
        "読み込む。ファイルが存在しない場合はエラーを返す。100KB を超える "
        "ファイルは読み込めない (コンテキストウィンドウ保護のため)。"
        "相対パスは workspace/ ルートを基準に解決される。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": (
                    "読み込むファイルのパス (例: README.md, src/index.ts)"
                ),
            },
        },
        "required": ["path"],
    },
    execute=_execute,
    needs_approval=False,  # 読み取りのみなので承認不要
)
