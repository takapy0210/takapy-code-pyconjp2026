"""Tool 層 — takapy-code の「手足」となるツール群。

readFile / writeFile / editFile / execCommand の 4 つを実装する。
すべて workspace/ ディレクトリ内に限定されるサンドボックス設計。
"""

from .read_file import read_file
from .write_file import write_file
from .edit_file import edit_file
from .exec_command import exec_command
from .workspace import WORKSPACE_ROOT, set_workspace_root

# 全ツールを 1 つにまとめた配列
all_tools = [read_file, write_file, edit_file, exec_command]

__all__ = [
    "read_file",
    "write_file",
    "edit_file",
    "exec_command",
    "all_tools",
    "WORKSPACE_ROOT",
    "set_workspace_root",
]
