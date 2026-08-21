# syntax=docker/dockerfile:1.7

# ---------------------------------------------------------------------------
# Stage 1: uv バイナリ
# ---------------------------------------------------------------------------
FROM ghcr.io/astral-sh/uv:latest AS uv-bin

# ---------------------------------------------------------------------------
# Stage 2: builder — 本番依存と takapy_code を site-packages にインストール
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS builder
COPY --from=uv-bin /uv /usr/local/bin/uv

WORKDIR /build
COPY pyproject.toml README.md ./
COPY takapy_code/ ./takapy_code/
# editable ではなく通常インストール → site-packages に takapy_code が入る
RUN uv pip install --system --no-cache-dir .

# ---------------------------------------------------------------------------
# Stage 3: runtime — 本番イメージ (slim)
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

# 非 root ユーザー
RUN groupadd -r takapycode \
 && useradd -r -g takapycode -u 1000 -d /home/takapycode -m takapycode \
 && mkdir -p /workspace \
 && chown -R takapycode:takapycode /workspace

# builder からインストール済みのパッケージとエントリポイントスクリプトをコピー
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin/takapy-code /usr/local/bin/takapy-code
COPY --from=builder /usr/local/bin/takapy-code-ext /usr/local/bin/takapy-code-ext

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /workspace
USER takapycode

ENTRYPOINT ["takapy-code", "--workspace", "/workspace"]
CMD ["--help"]

# ---------------------------------------------------------------------------
# Stage 4: dev — テスト/examples を実行できる開発用イメージ
# ---------------------------------------------------------------------------
FROM runtime AS dev
USER root
COPY --from=uv-bin /uv /usr/local/bin/uv
RUN uv pip install --system --no-cache-dir "pytest>=8.0" "pytest-asyncio>=0.23.0"
# ソースは docker-compose で bind mount される想定。
# bind mount しない単体実行でも動くよう、ソース全体もイメージに焼く。
COPY --chown=takapycode:takapycode . /opt/takapy_code
WORKDIR /opt/takapy_code
USER takapycode

# dev では takapy-code CLI ではなく自由にコマンドを実行したい
ENTRYPOINT []
CMD ["bash"]
