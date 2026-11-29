#!/usr/bin/env bash
# Kaggle setup. Run from anywhere:  bash /kaggle/working/atml-pa4/setup_kaggle.sh
# Needs: Internet ON in the notebook settings, GPU accelerator ON.
set -euo pipefail
WORK="${WORK:-/kaggle/working}"
DATA_REPO_URL="https://github.com/AbDu11aHHH/atml-pa4-datasets.git"
DATA_DIR="$WORK/atml-pa4-datasets"

# 1) course data repo (cloned next to this repo, never inside it)
if [ ! -d "$DATA_DIR/.git" ]; then git clone "$DATA_REPO_URL" "$DATA_DIR"; else echo "data repo already present: $DATA_DIR"; fi

# 2) pinned libs. torch / CUDA are NOT touched (Kaggle ships a matching build).
python -m pip install -q "transformers==4.57.1" "huggingface_hub==0.36.2" "datasets>=3,<5" scipy pandas matplotlib accelerate safetensors
python - <<'PY'
import torch, transformers, huggingface_hub
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| transformers", transformers.__version__, "| hub", huggingface_hub.__version__)
assert transformers.__version__ == "4.57.1" and huggingface_hub.__version__ == "0.36.2"
PY

# 3) public datasets
cd "$DATA_DIR"
if [ ! -f data/public_locked/gsm8k_train_locked.jsonl.gz ] || [ ! -f data/public_locked/wikitext2_test_windows_locked.jsonl.gz ] || [ ! -f data/public_locked/hellaswag_val_locked.jsonl.gz ] || [ ! -f data/public_locked/c4_validation_windows_locked.jsonl.gz ] || [ ! -f data/public_locked/c4_calibration_locked.jsonl.gz ]; then
  python scripts/setup_data.py --public
fi

# 4) Task 3 prefix banks (generated with the models, needs a CUDA GPU)
if [ ! -f data/prefix_banks/prefix_banks_locked.jsonl.gz ]; then
  python scripts/setup_data.py --prefix-banks
fi
python scripts/check_setup.py || true
echo "setup done"
