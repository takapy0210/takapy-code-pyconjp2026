"""
takapy_code/tools/workspace.py — サンドボックス用ヘルパ。

すべてのファイル操作を `workspace` ディレクトリ内に
閉じ込めるためのパス検証関数。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Union

# ワークスペースのデフォルト位置 (process.cwd()/workspace 相当)。
# CLI 実行時に set_workspace_root() で上書きできる。
WORKSPACE_ROOT: Path = Path(os.getcwd()) / "workspace"


def set_workspace_root(path: Union[str, os.PathLike]) -> None:
    """ワークスペースのルートを変更する (テスト/CLI 用)。"""
    global WORKSPACE_ROOT
    WORKSPACE_ROOT = Path(path).resolve()
    WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)


def resolve_in_workspace(relative_path: str) -> Path:
    """workspace 内の絶対パスに解決して、外側へのアクセスを拒否する。

    ステップ 1: path.resolve() で相対パスを絶対パスに変換
    ステップ 2: ワークスペース内かチェック (ディレクトリトラバーサル対策)
    """
    workspace = WORKSPACE_ROOT.resolve()
    workspace.mkdir(parents=True, exist_ok=True)

    absolute_path = (workspace / relative_path).resolve()
    # ワークスペース外を絶対拒否
    try:
        absolute_path.relative_to(workspace)
    except ValueError as exc:
        raise PermissionError(
            f"アクセス拒否: {relative_path!r} はワークスペース外です"
        ) from exc
    return absolute_path
