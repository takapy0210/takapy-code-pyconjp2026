"""takapy_code/ext/skills.py — /<name> = Markdown スキル (ストレッチ)。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict


def load_skills(workspace_root: Path) -> Dict[str, str]:
    """workspace/.takapy/skills/*.md を {名前: 本文} で返す。"""
    skills_dir = Path(workspace_root) / ".takapy" / "skills"
    if not skills_dir.is_dir():
        return {}
    return {
        p.stem: p.read_text(encoding="utf-8")
        for p in sorted(skills_dir.glob("*.md"))
    }
