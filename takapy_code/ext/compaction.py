"""takapy_code/ext/compaction.py — コンテキスト圧縮。

長い会話でコンテキストウィンドウが溢れる前に、古い履歴を LLM 自身に
要約させて置換する。判定は前ステップの実測 Usage.prompt_tokens を使い、
無ければ文字数 / 4 で推定する。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import List, Optional

from ..core.generate_text import generate_text
from ..types import LanguageModel, Message, Usage


@dataclass
class CompactionConfig:
    context_limit: int = 200_000
    threshold: float = 0.8      # 80% 超で発動
    keep_recent: int = 8        # 直近 8 メッセージは生のまま残す


def _estimate_tokens(messages: List[Message]) -> int:
    """粗い推定: 総文字数 / 4。"""
    return sum(len(m.content or "") for m in messages) // 4


def should_compact(
    last_usage: Optional[Usage],
    messages: List[Message],
    config: CompactionConfig,
) -> bool:
    if last_usage is not None and last_usage.prompt_tokens is not None:
        tokens = last_usage.prompt_tokens
    else:
        tokens = _estimate_tokens(messages)
    return tokens > config.context_limit * config.threshold


_SUMMARY_INSTRUCTIONS = (
    "あなたは会話履歴の要約者です。以下のコーディングエージェントの"
    "会話履歴を、後続の作業に必要な情報 (タスクの目的・変更した"
    "ファイル・判明した事実・未完了の作業) を落とさずに簡潔に"
    "要約してください。"
)


def _render_for_summary(messages: List[Message]) -> str:
    """要約対象の履歴をプレーンテキストに展開する。"""
    lines: List[str] = []
    for m in messages:
        if m.tool_calls:
            calls = ", ".join(f"{c.name}({c.args})" for c in m.tool_calls)
            lines.append(f"[{m.role}] ツール呼び出し: {calls}")
        else:
            lines.append(f"[{m.role}] {m.content}")
    return "\n".join(lines)


async def compact(
    model: LanguageModel,
    messages: List[Message],
    config: CompactionConfig,
) -> List[Message]:
    """古い履歴を要約して置換する。失敗したら元の履歴を返す (最善努力)。

    ⚠️ 分割点が assistant(tool_calls) と tool 結果のペアを引き裂くと
    API エラーになる。分割点を tool の連なりの手前 (= ペアの先頭の
    assistant まで) にずらすのが本関数の核。
    """
    system: Optional[Message] = None
    body = list(messages)
    if body and body[0].role == "system":
        system = body[0]
        body = body[1:]

    split = len(body) - config.keep_recent
    # 分割点が tool メッセージを指す間は手前にずらす
    # (残す側の先頭が tool にならない = ペアの assistant ごと残す)
    while split > 0 and body[split].role == "tool":
        split -= 1
    if split <= 0:
        return list(messages)  # 圧縮する古い部分が無い

    old, recent = body[:split], body[split:]

    try:
        summary = await generate_text(
            model=model,
            messages=[
                Message(role="system", content=_SUMMARY_INSTRUCTIONS),
                Message(role="user", content=_render_for_summary(old)),
            ],
        )
    except Exception as exc:
        sys.stderr.write(f"警告: 圧縮用の要約に失敗しました ({exc})。続行します\n")
        return list(messages)

    compacted: List[Message] = []
    if system is not None:
        compacted.append(system)
    compacted.append(
        Message(role="user", content=f"これまでの会話の要約:\n{summary.text}")
    )
    compacted.extend(recent)
    return compacted
