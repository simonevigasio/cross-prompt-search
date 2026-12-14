#!/usr/bin/env bash
# One-time setup on AAU AI-LAB / AI Cloud. From the repository root:
#
#   srun --mem=16G --cpus-per-task=4 --gres=gpu:1 --time=01:00:00 bash slurm/setup.sh
#
# Needs internet (pip, GitHub, Hugging Face). If the compute node has none, run it on the
# front-end node instead: `bash slurm/setup.sh` (light: ~2 GB of downloads).
#
# 1. venv on top of the AAU PyTorch container (torch/CUDA come from the container)
# 2. pip install the remaining packages
# 3. official ELF PyTorch code at the pinned commit -> .deps/elf-pytorch
# 4. pinned T5-small + T5-base, the ELF-B De-En and XSum checkpoints, WMT14 De-En and XSum
#    validation -> $HF_HOME
# 5. multi-model experiment (scripts/run_models.py): Cola DLM code (pinned, .deps/) and weights
#    (~9.3 GB) -> $HF_HOME. Skip with MODELS_PREFETCH=0; add the optional models with
#    MODELS_PREFETCH="cola-dlm langflow pixart-alpha plaid" (LangFlow ~0.5 GB, PixArt ~21.5 GB,
#    Plaid ~4.7 GB).
# 6. unit tests (CPU) + GPU check
set -euo pipefail
source "$(dirname "$0")/common.sh"
echo "container: $CONTAINER"
echo "venv:      $VENV"
echo "HF_HOME:   $HF_HOME"

if [ ! -x "$VENV/bin/python" ]; then
  "${CONTAINER_CMD[@]}" python3 -m venv --system-site-packages "$VENV"
  echo "$CONTAINER" > "$VENV/.container"
fi
# Do NOT reinstall torch: the container's build matches the cluster's CUDA driver.
in_container python -m pip install "transformers>=4.45,<5" "huggingface-hub>=0.25,<1" \
  "sentencepiece>=0.2" "einops>=0.7" numpy matplotlib pyarrow pytest
# multi-model experiment: Cola DLM (rotary), PixArt-α (diffusers), Plaid's upstream test (mup)
in_container python -m pip install "rotary-embedding-torch>=0.8.6" "diffusers==0.31.0" mup

if [ ! -d .deps/elf-pytorch ]; then
  in_container python scripts/prepare_elf.py || python3 scripts/prepare_elf.py
fi
in_container python scripts/prefetch.py
case "${MODELS_PREFETCH:-default}" in
  0) ;;
  default) in_container python scripts/prefetch_models.py ;;
  *) in_container python scripts/prefetch_models.py --models $MODELS_PREFETCH ;;
esac

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # tests must work offline, like the jobs
in_container python -m pytest -q
in_container python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', \
transformers.__version__, '| CUDA available:', torch.cuda.is_available(), \
torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
mkdir -p logs results
echo "Setup complete."
