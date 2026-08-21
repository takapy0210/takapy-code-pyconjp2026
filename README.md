# takapy-code — ピュア Python で実装するコーディングエージェント

> PyCon JP 2026 のトーク「作って理解するCoding Agent」の題材リポジトリです。
> 発表で扱ったコードをそのまま公開しています。

LangChain などのフレームワークに頼らず、Python 標準ライブラリと最小限の LLM SDK だけで実装したコーディングエージェント。最小実装 (`takapy_code/`) と、ストリーミング・コンテキスト圧縮・サブエージェント・MCP などを足した拡張 (`takapy_code/ext/`) の二層で構成しています。

- **3 つの LLM プロバイダー対応**: Anthropic / OpenAI / Google を同じインタフェースで切り替え可能
- **サンドボックス**: ファイル操作・コマンド実行は `workspace/` 内に限定
- **承認ポリシー**: 破壊的なツールは実行前にユーザー承認 / `--yolo` で自動承認
- **Docker 同梱**: ローカルに Python を入れずに `docker compose run` だけで動かせる

## 構成

```
takapy-code-pyconjp2026/
├── takapy_code/
│   ├── types.py              # 統一型 (Tool / Message / GenerateTextResult / LLMApiError)
│   ├── providers/
│   │   ├── anthropic_provider.py  # Anthropic プロバイダー
│   │   ├── openai_provider.py     # OpenAI プロバイダー
│   │   ├── google_provider.py     # Google プロバイダー
│   │   └── factory.py             # 環境変数ベースの Factory
│   ├── tools/
│   │   ├── read_file.py        # readFile
│   │   ├── write_file.py       # writeFile
│   │   ├── edit_file.py        # editFile
│   │   ├── exec_command.py     # execCommand
│   │   └── workspace.py        # サンドボックス
│   ├── core/
│   │   ├── generate_text.py    # 統一インタフェース
│   │   ├── approval.py         # 承認プロンプト
│   │   └── agent.py            # Agent クラス
│   └── cli.py                  # takapy-code CLI
├── examples/
│   ├── 03_multi_provider.py    # マルチプロバイダーのテスト
│   ├── 04_demo_tools.py        # ツールの動作確認
│   ├── 05_coding_agent.py      # while ループだけの最小エージェント
│   └── 06_takapy_code.py         # Agent クラスを使った takapy-code
├── tests/                      # ユニットテスト (実 API は呼ばない)
├── Dockerfile                  # マルチステージ (uv + runtime / dev)
├── docker-compose.yml          # cli / dev / test サービス
└── pyproject.toml
```

## クイックスタート

```bash
# 1. リポジトリを取得
git clone https://github.com/takapy0210/takapy-code-pyconjp2026.git
cd takapy-code-pyconjp2026

# 2. API キーを .env に書く (少なくとも 1 つあれば動く)
cp .env.example .env
$EDITOR .env

# 3a. Docker で実行 (ローカルに Python 不要)
mkdir -p workspace
docker compose run --rm cli "hello.py を作って Hello, World! を出力させて"

# 3b. または、ローカルで実行
pip install -e .
mkdir -p workspace
python -m takapy_code "hello.py を作って Hello, World! を出力させて"
```

## インストール

```bash
# 本番依存のみ
pip install -e .

# 開発時 (pytest と pytest-asyncio が入る)
pip install -e ".[dev]"
```

依存は `anthropic` / `openai` / `google-genai` / `python-dotenv`。Python は 3.10 以上が必要です。

## 環境変数

`.env.example` を `.env` にコピーし、必要な API キーを入れてください。**`takapy-code` 起動時にカレントディレクトリの `.env` が自動的に読み込まれます** (内部で `python-dotenv` を使用)。少なくとも 1 つのプロバイダーがあれば動きます。

| 変数 | 説明 |
| --- | --- |
| `ANTHROPIC_API_KEY` | Anthropic Claude 用 |
| `OPENAI_API_KEY` | OpenAI 用 |
| `GEMINI_API_KEY` | Google Gemini 用 |
| `LLM_PROVIDER` | `anthropic` / `openai` / `google` のいずれか (デフォルト: `anthropic`) |
| `LLM_MODEL` | モデル ID (省略可。プロバイダーごとのデフォルトを使う) |
| `LLM_API_KEY` | 上記キーを上書きしたいとき |

優先順位は **CLI 引数 > 環境変数 (`.env` 含む) > デフォルト** です。

## 使い方

### CLI

```bash
# Anthropic Claude で実行 (デフォルト)
python -m takapy_code "README.md のタイトルを大文字に変更して"

# プロバイダー / モデルを切り替え
python -m takapy_code --provider openai --model gpt-5-mini "calculator.py を書いて"
python -m takapy_code --provider google "tests/calculator_test.py を追加して"

# 承認スキップ (CI/CD 用)
python -m takapy_code --yolo "tests/ に pytest 用テストを追加して"

# 詳細ログ + 最大ステップ数を増やす
python -m takapy_code --verbose --max-steps 30 "..."

# ワークスペースを変更
python -m takapy_code --workspace /tmp/sandbox "..."
```

`--help` で全オプションを確認できます。

### ライブラリとして利用

```python
import asyncio
from takapy_code import Agent, AgentConfig
from takapy_code.core.approval import always_approve
from takapy_code.providers import create_anthropic
from takapy_code.tools import all_tools, set_workspace_root


async def main():
    set_workspace_root("workspace")
    anthropic = create_anthropic()
    agent = Agent(AgentConfig(
        name="my-agent",
        instructions="あなたはコーディングエージェントです。",
        model=anthropic("claude-sonnet-4-5-20250109"),
        tools=all_tools,
        max_steps=20,
        verbose=True,
        approval_func=always_approve,  # 対話プロンプトをスキップ
    ))
    result = await agent.generate("hello.py を作成して 'Hello, World!' を出力する")
    print(result["text"])


asyncio.run(main())
```

`approval_func` を省略すると `request_approval` (標準入力での y/n 確認) が使われます。

## Docker で使う

ローカルに Python を入れずに、`docker compose` だけで一通り動かせます。

### 準備

```bash
cp .env.example .env       # API キーを 1 つ以上記入する
mkdir -p workspace
docker compose build cli   # 省略可 (初回の run 時に自動でビルドされる)
```

### サービス

| サービス | ターゲット | 既定の実行内容 | 主な用途 |
| --- | --- | --- | --- |
| `cli` | `runtime` (slim) | `takapy-code --workspace /workspace` | 最小構成のワンショット実行 |
| `ext` | `runtime` (slim) | `takapy-code-ext --workspace /workspace` | 拡張版 (引数なしで REPL) |
| `dev` | `dev` | `bash` | ソースを bind mount した対話開発、examples 実行 |
| `test` | `dev` | `pytest -v` | テスト実行。CI でも使える |

`cli` / `ext` に渡した引数は、そのまま `takapy-code` / `takapy-code-ext` のオプションになります。

⚠️ `cli` / `ext` は `runtime` イメージにソースを焼き込んでいます (bind mount するのは `dev` / `test` だけ)。ソースを書き換えたら `docker compose build cli ext` で作り直さないと、古いコードのまま動きます。

### コア CLI (`cli` サービス)

```bash
# ヘルプ (引数を省略したときの既定の動作もこれ)
docker compose run --rm cli --help

# ワンショット実行
docker compose run --rm cli "hello.py を作って Hello, World! を出力させて"

# 思考ループの各ステップとツール呼び出しを表示する
docker compose run --rm cli --verbose "README.md のタイトルを大文字に変更して"

# 承認プロンプトをスキップする
docker compose run --rm cli --yolo "tests/ に pytest 用テストを追加して"

# 打ち切りステップ数を増やす
docker compose run --rm cli --max-steps 30 "..."

# プロバイダーとモデルを切り替える
docker compose run --rm cli --provider openai --model gpt-5-mini "calculator.py を書いて"
docker compose run --rm cli --provider google "tests/calculator_test.py を追加して"

# .env を使わず、その場で API キーを渡す
docker compose run --rm cli --api-key sk-... "..."

# システムプロンプトを差し替える
docker compose run --rm cli --instructions "あなたは Python の型ヒント専門家です。" "..."
```

`--workspace` は ENTRYPOINT で `/workspace` に固定してあります。別のディレクトリを触らせたいときは、`--workspace` ではなくマウント先を変えてください (後述)。

### 拡張版 (REPL / plan モード / MCP)

拡張版は `ext` サービスで動かします。イメージはコア CLI と共通で、エントリポイントが `takapy-code-ext` (console script) になっているだけなので、`cli` を `ext` に読み替えれば同じ形式で引数を渡せます。

```bash
# 対話 REPL — 引数なしで起動 (/quit /mode /tools /compact とスキルが使える)
docker compose run --rm ext

# ワンショット実行 (応答が逐次流れる)
docker compose run --rm ext "..."

# 計画だけ立てさせる (承認が必要なツールをすべて断る)
docker compose run --rm ext --mode plan "..."

# 承認をすべて通す
docker compose run --rm ext --mode yolo "..."

# 逐次表示をやめて一括で出す
docker compose run --rm ext --no-stream "..."

# コンテキスト圧縮の上限トークン数を変える (圧縮自体は既定で有効。既定値は 20 万)
docker compose run --rm ext --context-limit 100000 "..."

# MCP サーバのツールを足す (設定ファイルはコンテナから見える場所に置く)
docker compose run --rm -v "$(pwd)/mcp.json:/workspace/mcp.json" \
  ext --mcp-config /workspace/mcp.json "..."
```

ローカルでも `pip install -e .` すれば `takapy-code-ext` コマンドが入ります (`python -m takapy_code.ext` と同じ)。

REPL には複数行のプロンプトをそのまま貼り付けられます。端末は 1 回の読み取りで 1 行しか返さないため、貼り付けの続きが届いていれば取り切ってから 1 つのプロンプトとして扱っています (`ext/cli.py::_read_prompt`)。手入力で 1 行ずつ送る場合の挙動は変わりません。受け付けたプロンプトは `[受付: 6 行 / 214 文字]` のように表示されるので、貼り付けがどこまで 1 ターンとして送られたかが分かります (貼り付けは続きの行が届かなくなった時点で確定するため、そのあとに押した Enter は空行として黙って捨てられます)。

応答を待っている間は `⠹ processing... (3s)` のスピナーが出ます (`ext/cli.py::_Spinner`)。最初のトークンが届いた時点、および承認プロンプトの直前で自分の行を消して止まり、ツール実行後は次の LLM 呼び出しを待つ間だけ再開します。tty でないとき (パイプ / CI) は何も出しません。

Markdown スキルはホストの `workspace/.takapy/skills/*.md` に置けば、マウント経由でそのまま `/スキル名` として呼び出せます。

### 開発 (`dev` サービス)

`dev` はリポジトリ全体を `/opt/takapy_code` に bind mount するので、ホスト側の編集がそのまま反映されます。

```bash
# bash に入る
docker compose run --rm dev bash

# コマンドを直接渡す
docker compose run --rm dev python examples/04_demo_tools.py
docker compose run --rm dev python -m takapy_code.ext    # 拡張版をソースから動かす
```

### テスト (`test` サービス)

```bash
# すべて実行する
docker compose run --rm test

# テストを絞る (既定の command を上書きする)
docker compose run --rm test pytest -q -k workspace
docker compose run --rm test pytest -v tests/test_agent.py
```

### 環境変数とワークスペースの上書き

```bash
# .env を書き換えずにプロバイダーを変える
docker compose run --rm -e LLM_PROVIDER=openai -e LLM_MODEL=gpt-5-mini cli "..."

# 別のディレクトリをワークスペースとして渡す
docker compose run --rm -v "$(pwd)/sandbox:/workspace" cli "..."
```

### 非対話環境 (CI など) で動かす

承認プロンプトは端末からの入力を待つため、非対話で回すときは承認の指定と TTY の無効化を組み合わせます。

```bash
docker compose run --rm -T cli --yolo "..."
```

承認プロンプトを表示したまま自動で答えたい場合は、標準入力を流し込みます。

```bash
printf 'y\n' | docker compose run --rm -T cli --verbose "..."
```

### 後片付け

```bash
docker image rm takapy-code:latest takapy-code:dev
```

設計のポイント:

- **マルチステージ**: `uv-bin` → `builder` → `runtime` → `dev` の 4 段で構成。`runtime` は非 root ユーザー `takapycode` (UID 1000) で動くスリムなイメージ。
- **ワークスペースマウント**: ホストの `./workspace` がコンテナの `/workspace` にマウントされる。エージェントが生成・編集したファイルはそのままホストに残る。
- **`.env` は任意**: `env_file` は `required: false` にしているので、`.env` が無くても compose は警告のみで動く (API キーが必要なコマンドは当然失敗する)。

## テスト

```bash
# ローカル (dev 依存が必要)
pip install -e ".[dev]"
pytest -v

# Docker (ローカルに何もなくても OK)
docker compose run --rm test
```

テストはネットワーク・実 API を一切使いません (フェイクモデル / モンキーパッチで完結)。

## 実装メモ

1. **Google プロバイダー**: 公式 `google-genai` SDK が同期 API のため `asyncio.to_thread` で逃がしている。
2. **`.env` 自動読み込み**: CLI 起動時に CWD の `.env` を読む (`python-dotenv`)。
3. **キャンセル**: `GenerateParams.cancel_event` (`asyncio.Event`) は枠のみで、REPL の Ctrl+C はターンの `Task` を `cancel` する方式で実現している。

## 安全性に関する注意

本実装は **ワークスペース外への書き込みを禁止** しています。
`execCommand` はホワイトリストに無いコマンドを拒否し、シェルメタ文字を含むコマンドも実行しません。

**本番環境やネットから取ってきたタスクを動かす場合は、必ず Docker (`docker compose run --rm cli ...`) で隔離してください。** ホストとの接点は `./workspace` ボリュームと環境変数だけになります。
