#!/usr/bin/env bash
# Run in a fresh Python 3.12 venv on Linux.
set -euo pipefail
cd "$(dirname "$0")/../.."
mode=${1:-cpu}
case "$mode" in
  cpu) index=cpu ;;
  gpu) index=cu124 ;;
  *) echo 'Usage: bash exp/alfworld/install_server.sh [cpu|gpu]' >&2; exit 2 ;;
esac
python -c 'import sys; assert sys.prefix != sys.base_prefix, "Activate a fresh venv first"'
python -m pip install -U pip "setuptools<81" wheel "cmake<4" ninja packaging psutil
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url "https://download.pytorch.org/whl/$index"
deps=( "transformers==4.51.3" "huggingface-hub==0.34.6" "datasets==3.6.0" "ray[default]==2.48.0" "tensordict==0.8.3"
  "alfworld==0.4.2" "textworld[pddl]==1.8.0" gymnasium==0.29.1 "numpy<2" "pyarrow>=19" pandas scipy pytest hydra-core codetiming termcolor pyyaml )
if [[ $mode == gpu ]]; then
  python -m pip install "${deps[@]}" -e . vllm==0.8.5 stable-baselines3==2.6.0 torchdata==0.11.0 "peft==0.15.2"
  MAX_JOBS="${MAX_JOBS:-4}" python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
else
  python -m pip install "${deps[@]}"
fi
python -m pip check
