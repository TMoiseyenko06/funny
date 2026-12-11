#!/usr/bin/env bash
# One-shot installer for a vast.ai (or any Linux + NVIDIA GPU) machine.
# Usage:  bash setup_vast.sh
set -euo pipefail
cd "$(dirname "$0")"

SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"

echo "==> [1/5] System packages (ffmpeg)"
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update -y
$SUDO apt-get install -y --no-install-recommends ffmpeg curl ca-certificates git

echo "==> [2/5] uv + Python 3.12 virtualenv (.venv)"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
uv venv --python 3.12 --allow-existing .venv

echo "==> [3/5] Python packages"
CUDA_MAJOR=$(nvidia-smi 2>/dev/null | grep -oP 'CUDA Version:\s*\K[0-9]+' || echo 0)
echo "    Driver supports CUDA ${CUDA_MAJOR}.x"
if [ "$CUDA_MAJOR" -ge 13 ]; then
  ORT='onnxruntime-gpu[cuda,cudnn]>=1.28'
elif [ "$CUDA_MAJOR" -ge 12 ]; then
  ORT='onnxruntime-gpu[cuda,cudnn]==1.26.0'
else
  echo "    WARNING: no NVIDIA GPU / driver too old (need CUDA 12+). Installing CPU version (very slow)."
  ORT='onnxruntime'
fi
uv pip install --python .venv/bin/python -r requirements.txt "$ORT"

echo "==> [4/5] AI models (~1.6 GB)"
.venv/bin/python download_models.py

echo "==> [5/5] GPU check"
.venv/bin/python check_gpu.py || echo "!! GPU check failed – see SETUP_GUIDE.md > Troubleshooting"

echo
echo "Setup complete. Start the web app with:   bash start.sh"
