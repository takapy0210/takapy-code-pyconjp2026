"""Core layer — 統一インタフェース / Agent クラス / 承認ポリシー。"""

from .generate_text import generate_text
from .approval import request_approval
from .agent import Agent, AgentConfig

__all__ = ["generate_text", "request_approval", "Agent", "AgentConfig"]
