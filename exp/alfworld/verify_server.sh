#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
cache=${STUDY_CACHE:-"$PWD/.study-cache"}
export ALFWORLD_DATA=${ALFWORLD_DATA:-"$PWD/../alfdata"}
export TOKENIZER_JSON=${TOKENIZER_JSON:-"$cache/tokenizer.json"}
mkdir -p "$cache" "$ALFWORLD_DATA"
check() {
  python - "$1" "$2" <<'PY'
import hashlib,sys
from pathlib import Path
with open(sys.argv[1],"rb") as f:
    actual = hashlib.file_digest(f, "sha256").hexdigest()
if actual != sys.argv[2]:
    raise SystemExit(f"SHA256 mismatch: {Path(sys.argv[1])} ({actual})")
PY
}
fetch() {
  local file=$1 hash=$2 url=$3
  if [[ ! -f "$file" ]]; then
    mkdir -p "$(dirname "$file")"
    curl --retry 3 --fail --location --show-error "$url" -o "$file.part"
    check "$file.part" "$hash"
    mv "$file.part" "$file"
  fi
  check "$file" "$hash"
}
if [[ ! -d "$ALFWORLD_DATA/json_2.1.1/train" ]]; then
  fetch "$cache/official-games.zip" eea90499df27b9cb3147d1d1927264146d38194b575e25f70a82875545742dcb https://github.com/alfworld/alfworld/releases/download/0.4.0/json_2.1.2_tw-pddl.zip
  fetch "$cache/trajectories.zip" 25171f16e20ad7b048c47275c45b0babf3aa1cbab29cec97387922350a9844bc https://github.com/alfworld/alfworld/releases/download/0.2.2/json_2.1.1_json.zip
  unzip -qn "$cache/official-games.zip" -d "$ALFWORLD_DATA"
  unzip -qn "$cache/trajectories.zip" -d "$ALFWORLD_DATA"
fi
fetch "$TOKENIZER_JSON" c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539 https://modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct/resolve/master/tokenizer.json
python -m exp.latent.splits > "$cache/tasks.tsv"
cmp evidence/tasks.tsv "$cache/tasks.tsv"
python -m exp.latent.probe > "$cache/facts.jsonl"
python -m pytest -q exp/latent/test_study.py
for arm in R EnvRL EnvRL-SP T V V-raw V-mean P VP VP-perm VP-self V-shadow; do
  OUT="$cache/$arm" CONFIG_ONLY=1 bash exp/alfworld/run_study.sh "$arm" > "$cache/$arm.txt"
  echo "$arm config OK"
done
python -c 'import torch; print("Torch", torch.__version__, "CUDA devices", torch.cuda.device_count())'
echo "Verification complete. No training launched. Logs: $cache"
