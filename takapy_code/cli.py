"""
takapy_code/cli.py — takapy-code CLI。

最低限のコーディングエージェント CLI。
`takapy-code <task>` 形式のコマンドラインインタフェースを提供する。

使い方::

    $ python -m takapy_code "calculator.py にテストを追加して"
    $ python -m takapy_code --yolo "..."          # 承認スキップ
    $ python -m takapy_code --provider openai --model gpt-5-mini "..."
    $ python -m takapy_code --max-steps 30 "..."

環境変数 (.env からも読み込まれる):
    ANTHROPIC_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY
    LLM_PROVIDER (anthropic|openai|google)
    LLM_MODEL    (モデル ID)
    LLM_API_KEY  (上書き用)
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from .core.agent import Agent, AgentConfig
from .core.approval import always_approve, request_approval
from .providers import create_model_from_env
from .tools import all_tools, set_workspace_root


DEFAULT_INSTRUCTIONS = """
あなたは takapy-code というシンプルで信頼性の高いコーディング
エージェントです。ユーザーから与えられたタスクを、提供された
ツール (readFile / writeFile / editFile / execCommand) を使って
段階的に解決してください。

判断の指針:
- ファイルを変更する前に必ず内容を確認すること (readFile)
- 既存ファイルの修正には editFile を使うこと (writeFile より安全)
- writeFile は新規作成のみに使うこと
- コマンド実行は最小限に。安全性が確認できないコマンドは避けること
- 完了したらユーザーに結果を簡潔に報告すること
""".strip()


def _build_model(args: argparse.Namespace):
    """CLI 引数から LanguageModel を構築する。

    CLI 引数が指定されていれば対応する環境変数を一時的に上書きしてから
    create_model_from_env() に委譲する。これにより factory との重複を排し、
    かつ CLI 引数 > 環境変数 > デフォルトの優先順位が自動的に維持される。
    """
    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider
    if args.model:
        os.environ["LLM_MODEL"] = args.model
    if args.api_key:
        os.environ["LLM_API_KEY"] = args.api_key
    try:
        return create_model_from_env()
    except ValueError as exc:
        # 未知の provider 等は CLI として SystemExit でユーザーに返す
        raise SystemExit(str(exc)) from exc


def _parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="takapy-code",
        description="takapy-code — ピュア Python 実装のコーディングエージェント",
    )
    parser.add_argument(
        "task",
        nargs="?",
        help="エージェントへの指示。省略時は標準入力から読み込む。",
    )
    parser.add_argument(
        "--workspace",
        default=str(Path.cwd() / "workspace"),
        help="作業ディレクトリ (デフォルト: ./workspace)",
    )
    parser.add_argument(
        "--provider",
        choices=["anthropic", "openai", "google"],
        help="使用する LLM プロバイダー (環境変数 LLM_PROVIDER でも指定可)",
    )
    parser.add_argument(
        "--model",
        help="モデル ID (省略時はプロバイダーごとのデフォルト)",
    )
    parser.add_argument(
        "--api-key",
        help="API キー (省略時は ANTHROPIC_API_KEY 等を使用)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=20,
        help="最大ステップ数 (無限ループの防止)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="詳細ログを出力する",
    )
    parser.add_argument(
        "--yolo",
        action="store_true",
        help="承認をスキップして自動実行する (CI/CD 用)",
    )
    parser.add_argument(
        "--instructions",
        default=DEFAULT_INSTRUCTIONS,
        help="システムプロンプトの上書き",
    )
    return parser.parse_args(argv)


async def _run(args: argparse.Namespace) -> int:
    # ワークスペース初期化
    workspace = Path(args.workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    set_workspace_root(workspace)

    # タスクが渡されていなければ stdin から読み込む
    task = args.task
    if not task:
        sys.stdout.write("タスクを入力してください: ")
        sys.stdout.flush()
        task = sys.stdin.read().strip()
    if not task:
        sys.stderr.write("タスクが指定されていません。\n")
        return 1

    model = _build_model(args)

    agent = Agent(
        AgentConfig(
            name="takapy-code",
            instructions=args.instructions,
            model=model,
            tools=all_tools,
            max_steps=args.max_steps,
            verbose=args.verbose,
            approval_func=always_approve if args.yolo else request_approval,
        )
    )

    sys.stdout.write(f"# takapy-code (workspace: {workspace})\n")
    sys.stdout.write(f"# タスク: {task}\n\n")
    sys.stdout.flush()

    result = await agent.generate(task)

    sys.stdout.write("\n--- 完了 ---\n")
    sys.stdout.write(result["text"] + "\n")
    return 0


def main(argv: Optional[list] = None) -> int:
    # .env を CWD から読み込む (なければ何もしない)。
    # 既に環境変数で指定されている値は上書きしない (override=False)。
    load_dotenv(override=False)

    args = _parse_args(argv)
    try:
        return asyncio.run(_run(args))
    except KeyboardInterrupt:
        sys.stderr.write("\n[中断されました]\n")
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
