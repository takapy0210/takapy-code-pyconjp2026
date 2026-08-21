"""
takapy_code/types.py — 統一された型定義

すべてのプロバイダー (OpenAI / Anthropic / Google) でも変わらない
「会話の構造」だけを型として固定する。プロバイダー固有の部分は
プロバイダー層で吸収する。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Protocol,
    Union,
)


# ---------------------------------------------------------------------------
# Tool 型: ツールの定義
# ---------------------------------------------------------------------------

# JSON Schema 形式のパラメータ定義 (LLM が理解できる形式)
JsonSchema = Dict[str, Any]

# ツール実行関数の型。引数は LLM が生成したオブジェクト (dict)。
# 戻り値は文字列で、LLM への中間応答として渡される。
ToolExecuteFn = Callable[[Dict[str, Any]], Awaitable[str]]


@dataclass
class Tool:
    """ツールの定義 (定義+処理+承認フラグ)。

    parameters は JSON Schema、execute は実際の処理、
    needs_approval は実行前にユーザーの承認を要求するか
    どうかを表すフラグ。
    """

    name: str
    description: str
    parameters: JsonSchema
    execute: ToolExecuteFn
    # デフォルトは承認不要 (= False)
    needs_approval: bool = False


# ---------------------------------------------------------------------------
# ToolCall / ToolResult 型: ツール呼び出しと結果
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    """LLM から返ってきた「このツールを呼び出してほしい」リクエスト。"""

    tool_call_id: str  # 呼び出しを一意に識別する ID
    name: str
    args: Dict[str, Any]


@dataclass
class ToolResult:
    """ツール実行結果 (会話履歴に追加するためのもの)。"""

    tool_call_id: str
    result: str


# ---------------------------------------------------------------------------
# Message 型: 会話の最小単位
# ---------------------------------------------------------------------------


@dataclass
class Message:
    """会話メッセージ。

    role ごとに利用するフィールドが異なる:
      - 'system' | 'user': content (str) のみ
      - 'assistant': content + 任意で tool_calls
      - 'tool': content + tool_call_id + name
    """

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    # assistant の応答に含まれることがあるツール呼び出し
    tool_calls: Optional[List[ToolCall]] = None
    # tool ロールでツール結果を返すときに使う
    tool_call_id: Optional[str] = None
    name: Optional[str] = None


# ---------------------------------------------------------------------------
# Usage / GenerateTextResult / GenerateParams
# ---------------------------------------------------------------------------


@dataclass
class Usage:
    """トークン使用量。プロバイダーによって欠損する場合がある。"""

    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None


FinishReason = Literal["stop", "length", "content_filter", "tool_calls", "error"]


@dataclass
class GenerateTextResult:
    """generate_text() の戻り値 (統一フォーマット)。"""

    text: str
    finish_reason: FinishReason
    tool_calls: Optional[List[ToolCall]] = None
    usage: Optional[Usage] = None


@dataclass
class GenerateParams:
    """LanguageModel.do_generate() に渡す共通パラメータ。"""

    messages: List[Message]
    tools: Optional[List[Tool]] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    # asyncio.Event でタイムアウト/キャンセル制御を行う
    cancel_event: Optional[asyncio.Event] = None


# ---------------------------------------------------------------------------
# LanguageModel / Provider
# ---------------------------------------------------------------------------


class LanguageModel(Protocol):
    """すべてのプロバイダーが実装する共通インタフェース。

    do_generate メソッドだけを要求する非常にシンプルな型。
    """

    async def do_generate(self, params: GenerateParams) -> GenerateTextResult:
        ...


# Provider はモデル ID を渡すと LanguageModel インスタンスを返す関数。
# (例: anthropic = create_anthropic(); model = anthropic("claude-sonnet-4-5"))
Provider = Callable[[str], LanguageModel]


# ---------------------------------------------------------------------------
# LLM API エラーの統一型
# ---------------------------------------------------------------------------


class LLMApiError(Exception):
    """各プロバイダー固有のエラーを統一して扱うための例外。"""

    def __init__(
        self,
        status: int,
        provider: str,
        code: Optional[str] = None,
        message: Optional[str] = None,
        raw: Any = None,
    ) -> None:
        super().__init__(
            message or f"LLM API Error: {provider} returned status {status}"
        )
        self.status = status
        self.provider = provider
        self.code = code
        self.raw = raw

    def __repr__(self) -> str:  # pragma: no cover - 表示用
        return (
            f"LLMApiError(status={self.status}, provider={self.provider!r}, "
            f"code={self.code!r}, message={self.args[0]!r})"
        )


__all__ = [
    "JsonSchema",
    "ToolExecuteFn",
    "Tool",
    "ToolCall",
    "ToolResult",
    "Message",
    "Usage",
    "FinishReason",
    "GenerateTextResult",
    "GenerateParams",
    "LanguageModel",
    "Provider",
    "LLMApiError",
]
