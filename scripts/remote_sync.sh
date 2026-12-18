#!/usr/bin/env bash
# rsync the repo to the GPU box. Never touches the remote venv or caches.
set -euo pipefail
HOST="${GRADSMITH_HOST:-tyer}"
REMOTE_DIR="${GRADSMITH_REMOTE_DIR:-gradsmith}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
rsync -az --delete \
  --exclude '.venv' --exclude 'lean/.lake' --exclude '__pycache__' --exclude '.pytest_cache' \
  --exclude '.hypothesis' --exclude '.git' --exclude '*.pyc' --exclude 'out/' --exclude 'results/' \
  "$ROOT/" "$HOST:$REMOTE_DIR/"
