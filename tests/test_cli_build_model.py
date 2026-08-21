"""
tests/test_cli_build_model.py — cli._build_model の挙動検証。

CLI 引数 > 環境変数 > デフォルト の優先順位を確認する。
LLM SDK は呼ばないように、create_anthropic/openai/google を
モンキーパッチして「呼び出された引数」だけを記録する。
"""

from __future__ import annotations

import argparse
from typing import Any, Dict

import pytest

from takapy_code import cli as cli_module


class _CapturingProvider:
    """provider(model_id) が呼ばれたらモデル ID を保存するだけのダミー。"""

    def __init__(self, name: str, captured: Dict[str, Any]) -> None:
        self.name = name
        self.captured = captured

    def __call__(self, model_id: str) -> Any:
        self.captured["provider"] = self.name
        self.captured["model_id"] = model_id
        return object()  # ダミーモデル


@pytest.fixture
def captured_calls(monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    """create_anthropic/openai/google をキャプチャに置き換える。"""
    captured: Dict[str, Any] = {}

    def fake_anthropic(api_key=None, **_):
        captured["api_key_anthropic"] = api_key
        return _CapturingProvider("anthropic", captured)

    def fake_openai(api_key=None, **_):
        captured["api_key_openai"] = api_key
        return _CapturingProvider("openai", captured)

    def fake_google(api_key=None, **_):
        captured["api_key_google"] = api_key
        return _CapturingProvider("google", captured)

    # factory が直接 import しているシンボル + cli が import している可能性のあるシンボルの両方を差し替え
    monkeypatch.setattr("takapy_code.providers.factory.create_anthropic", fake_anthropic)
    monkeypatch.setattr("takapy_code.providers.factory.create_openai", fake_openai)
    monkeypatch.setattr("takapy_code.providers.factory.create_google", fake_google)
    monkeypatch.setattr(cli_module, "create_anthropic", fake_anthropic, raising=False)
    monkeypatch.setattr(cli_module, "create_openai", fake_openai, raising=False)
    monkeypatch.setattr(cli_module, "create_google", fake_google, raising=False)
    return captured


def _ns(**kwargs) -> argparse.Namespace:
    """_build_model に渡す Namespace を作るヘルパ。"""
    defaults = dict(provider=None, model=None, api_key=None)
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def test_build_model_defaults_to_anthropic(
    captured_calls: Dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """環境変数も CLI 引数もない場合は anthropic + デフォルトモデルになる。"""
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    cli_module._build_model(_ns())
    assert captured_calls["provider"] == "anthropic"
    assert captured_calls["model_id"] == "claude-sonnet-4-5-20250109"


def test_build_model_reads_env(
    captured_calls: Dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """環境変数のみ指定すると、その provider/model になる。"""
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-5-mini")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    cli_module._build_model(_ns())
    assert captured_calls["provider"] == "openai"
    assert captured_calls["model_id"] == "gpt-5-mini"


def test_build_model_cli_overrides_env(
    captured_calls: Dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI 引数は環境変数を上書きする。"""
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-5-mini")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    cli_module._build_model(_ns(provider="google", model="gemini-2.5-flash"))
    assert captured_calls["provider"] == "google"
    assert captured_calls["model_id"] == "gemini-2.5-flash"


def test_build_model_api_key_override(
    captured_calls: Dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI で --api-key を渡したら、その値が provider に渡る。"""
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    cli_module._build_model(_ns(api_key="sk-test-123"))
    # _build_model 内で os.environ["LLM_API_KEY"] = "sk-test-123" にセットされ、
    # factory.create_anthropic(api_key="sk-test-123") として呼ばれる。
    assert captured_calls["api_key_anthropic"] == "sk-test-123"
