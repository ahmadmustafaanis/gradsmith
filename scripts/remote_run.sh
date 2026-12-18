#!/usr/bin/env bash
# Sync, then run a command in ~/gradsmith on the GPU box with its venv, e.g.
#   scripts/remote_run.sh python -m pytest tests/gpu -q
#   scripts/remote_run.sh python bench/kernels.py
set -euo pipefail
HOST="${GRADSMITH_HOST:-tyer}"
REMOTE_DIR="${GRADSMITH_REMOTE_DIR:-gradsmith}"
"$(dirname "$0")/remote_sync.sh"
printf -v CMD '%q ' "$@"
ssh "$HOST" "cd ~/$REMOTE_DIR && export PATH=\$HOME/$REMOTE_DIR/.venv/bin:\$PATH PYTHONPATH=\$HOME/$REMOTE_DIR && $CMD"
