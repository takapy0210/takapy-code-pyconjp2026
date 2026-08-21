"""tests/test_skills.py — Markdown スキルの読み込み検証。"""
from __future__ import annotations

from pathlib import Path

from takapy_code.ext.skills import load_skills


def test_load_skills_reads_markdown_files(tmp_path: Path) -> None:
    skills_dir = tmp_path / ".takapy" / "skills"
    skills_dir.mkdir(parents=True)
    (skills_dir / "review.md").write_text("コードをレビューして", encoding="utf-8")
    skills = load_skills(tmp_path)
    assert skills == {"review": "コードをレビューして"}


def test_load_skills_returns_empty_when_dir_missing(tmp_path: Path) -> None:
    assert load_skills(tmp_path) == {}


def test_handle_slash_command_expands_skill(tmp_path: Path) -> None:
    from takapy_code.ext.cli import ReplState, handle_slash_command

    skills_dir = tmp_path / ".takapy" / "skills"
    skills_dir.mkdir(parents=True)
    (skills_dir / "review.md").write_text("コードをレビューして", encoding="utf-8")

    state = ReplState(mode="default", messages=None, agent=object(), workspace=tmp_path)
    result = handle_slash_command("/review このファイル", state)
    assert result == "__skill__:コードをレビューして\n\nこのファイル"


def test_handle_slash_command_unknown_without_skill(tmp_path: Path) -> None:
    from takapy_code.ext.cli import ReplState, handle_slash_command

    state = ReplState(mode="default", messages=None, agent=object(), workspace=tmp_path)
    result = handle_slash_command("/nope arg", state)
    assert result is not None
    assert result.startswith("不明なコマンド")
