"""
examples/04_demo_tools.py — ツールの動作確認

LLM を介さずにツール自体が正しく動作するかを確認するスクリプト。
4 つのツール (readFile / writeFile / editFile / execCommand) を直接
呼び出して、ワークスペース外アクセスが拒否されることも確認する。
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from takapy_code.tools import (
    edit_file,
    exec_command,
    read_file,
    set_workspace_root,
    write_file,
)


async def main() -> None:
    workspace = Path.cwd() / "workspace"
    workspace.mkdir(exist_ok=True)
    set_workspace_root(workspace)

    print("=== ツール動作確認 ===")

    # 1. writeFile
    print("\n1. writeFile: テストファイルを作成")
    result = await write_file.execute(
        {"path": "test.txt", "content": "Hello from takapy-code!\nThis is a test file."}
    )
    print(f"  結果: {result}")

    # 2. readFile
    print("\n2. readFile: 作成したファイルを読み込み")
    result = await read_file.execute({"path": "test.txt"})
    print("  内容:")
    print(result)

    # 3. editFile
    print("\n3. editFile: ファイルの一部を編集")
    result = await edit_file.execute(
        {
            "path": "test.txt",
            "oldText": "Hello from takapy-code!",
            "newText": "Hello from takapy-code Agent!",
        }
    )
    print(f"  結果: {result}")

    # 4. readFile (再)
    print("\n4. readFile: 編集後のファイルを確認")
    result = await read_file.execute({"path": "test.txt"})
    print("  内容:")
    print(result)

    # 5. execCommand
    print("\n5. execCommand: ワークスペースのファイル一覧")
    result = await exec_command.execute({"command": "ls -la"})
    print("  結果:")
    print(result)

    # 6. エラーケース: 存在しないファイル
    print("\n6. エラーケース: 存在しないファイルを読み込み")
    try:
        await read_file.execute({"path": "nonexistent.txt"})
    except Exception as error:
        print(f"  期待どおりのエラー: {error}")

    # 7. セキュリティチェック: ワークスペース外アクセス
    print("\n7. セキュリティチェック: ワークスペース外へのアクセス")
    try:
        await read_file.execute({"path": "../../.env"})
    except Exception as error:
        print(f"  期待どおりのエラー: {error}")

    print("\n=== 動作確認完了 ===")


if __name__ == "__main__":
    asyncio.run(main())
