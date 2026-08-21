"""
takapy_code/tools/edit_file.py — editFile ツール。

差分編集モデルを採用:
  - oldText が現在のファイル内容に 1 回だけ出現する場合のみ、
    1 回だけ newText に置換する
  - 0 回または 2 回以上見つかったらエラーを返す (LLM に再考を促す)

これにより writeFile のように「全体を書き換えて発散する」
リスクを抑え、トークン消費も減らせる。
"""

from __future__ import annotations

from typing import Any, Dict

from ..types import Tool
from .workspace import resolve_in_workspace


async def _execute(args: Dict[str, Any]) -> str:
    path = args.get("path")
    old_text = args.get("oldText")
    new_text = args.get("newText")

    if not isinstance(path, str) or not path:
        raise ValueError("path は必須です (string)")
    if not isinstance(old_text, str):
        raise ValueError("oldText は必須です (string)")
    if not isinstance(new_text, str):
        raise ValueError("newText は必須です (string)")

    absolute_path = resolve_in_workspace(path)
    if not absolute_path.exists():
        raise FileNotFoundError(f"ファイルが見つかりません: {path}")

    content = absolute_path.read_text(encoding="utf-8")

    # 一意性チェック (出現回数を数える)
    count = content.count(old_text)
    if count == 0:
        # 50 文字以内の oldText はサンプルとしてエラーに含める
        sample = old_text if len(old_text) < 50 else old_text[:50] + "..."
        raise ValueError(
            f"oldText が見つかりません: {sample!r} (パス: {path})"
        )
    if count > 1:
        raise ValueError(
            f"複数の候補が見つかりました ({count} 件)。 "
            f"より具体的な範囲を指定してください。 (パス: {path})"
        )

    updated = content.replace(old_text, new_text, 1)
    absolute_path.write_text(updated, encoding="utf-8")

    return (
        f"ファイルを編集しました: "
        f"{old_text[:30]}... → {new_text[:30]}... (パス: {path})"
    )


edit_file: Tool = Tool(
    name="editFile",
    description=(
        "ファイルの一部 (oldText) を newText に置き換える。"
        "oldText が複数回出現する場合や見つからない場合はエラー。"
        "writeFile に比べトークン消費が少なく、変更履歴も明示的になる。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "編集するファイルのパス",
            },
            "oldText": {
                "type": "string",
                "description": (
                    "変更前のテキスト。一意に特定できる範囲を指定すること"
                ),
            },
            "newText": {
                "type": "string",
                "description": "変更後のテキスト",
            },
        },
        "required": ["path", "oldText", "newText"],
    },
    execute=_execute,
    needs_approval=True,  # ファイル編集は承認が必要
)
