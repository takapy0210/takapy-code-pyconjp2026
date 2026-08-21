"""
takapy_code/providers/factory.py — 環境変数ベースの Provider 選択。

環境変数 LLM_PROVIDER / LLM_MODEL / LLM_API_KEY を読んで、
適切なプロバイダーとモデルを返す。CLI が Agent の初期設定として使う。
"""

from __future__ import annotations

import os
from typing import Optional

from ..types import LanguageModel
from .anthropic_provider import create_anthropic
from .openai_provider import create_openai
from .google_provider import create_google


def create_model_from_env() -> LanguageModel:
    """環境変数からモデルを構築する。

    LLM_PROVIDER : "anthropic" | "openai" | "google"
    LLM_MODEL    : モデル名 (例: claude-sonnet-4-5-20250109)
    LLM_API_KEY  : 任意。指定しない場合は各社の標準環境変数を使う
    """
    provider_name = (os.environ.get("LLM_PROVIDER") or "anthropic").lower()
    model_id: Optional[str] = os.environ.get("LLM_MODEL")
    api_key: Optional[str] = os.environ.get("LLM_API_KEY")

    if provider_name == "anthropic":
        provider = create_anthropic(api_key=api_key)
        return provider(model_id or "claude-sonnet-4-5-20250109")
    if provider_name == "openai":
        provider = create_openai(api_key=api_key)
        return provider(model_id or "gpt-5-mini")
    if provider_name == "google":
        provider = create_google(api_key=api_key)
        return provider(model_id or "gemini-2.5-flash")
    raise ValueError(
        f"未知の LLM_PROVIDER: {provider_name!r}. "
        "anthropic / openai / google のいずれかを指定してください。"
    )
