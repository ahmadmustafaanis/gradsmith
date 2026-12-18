#!/usr/bin/env bash
# Create ~/gradsmith on the GPU box with a lean uv venv (Python 3.12, torch cu124 + triton,
# pytest, hypothesis). Idempotent. Refuses to install with < 8 GB free on the target disk.
set -euo pipefail
HOST="${GRADSMITH_HOST:-tyer}"
REMOTE_DIR="${GRADSMITH_REMOTE_DIR:-gradsmith}"
TORCH_VERSION="${TORCH_VERSION:-2.6.0}"
MIN_FREE_GB="${MIN_FREE_GB:-8}"

ssh "$HOST" bash -s -- "$REMOTE_DIR" "$TORCH_VERSION" "$MIN_FREE_GB" <<'REMOTE'
set -euo pipefail
DIR="$HOME/$1"; TORCH_VERSION="$2"; MIN_FREE_GB="$3"
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
mkdir -p "$DIR"
free_gb=$(df -BG --output=avail "$DIR" | tail -1 | tr -dc '0-9')
echo "free disk before install: ${free_gb} GB"
if [ ! -x "$DIR/.venv/bin/python" ] || ! "$DIR/.venv/bin/python" -c "import torch, triton" 2>/dev/null; then
  if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
    echo "refusing to install: only ${free_gb} GB free (< ${MIN_FREE_GB} GB)" >&2; exit 1
  fi
  "$UV" venv --python 3.12 "$DIR/.venv"
  # torch cu124 wheel pulls the matching triton; uv hardlinks from its cache (same filesystem),
  # so the venv does not double the disk cost.
  "$UV" pip install --python "$DIR/.venv/bin/python" \
      --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple \
      --index-strategy unsafe-best-match \
      "torch==${TORCH_VERSION}" numpy pytest hypothesis
fi
"$DIR/.venv/bin/python" -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
df -h "$DIR" | tail -1
REMOTE
