#!/usr/bin/env bash
# Full pipeline on an AWS GPU instance (Deep Learning AMI with PyTorch).
#
#   bash scripts/aws_train.sh              # stage 1 + stage 2 + evaluation
#   SHUTDOWN=1 bash scripts/aws_train.sh   # same, then stop the instance (also on failure)
#
# Safe to re-run: finished stages are skipped and an interrupted stage resumes
# from its last checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

if [ "${SHUTDOWN:-0}" = "1" ]; then
    # stop the instance when the script exits for any reason, so a crash does not keep billing
    trap 'echo "Stopping instance in 1 minute (sudo shutdown -c to cancel)"; sudo shutdown -h +1' EXIT
fi

# --- Python environment -------------------------------------------------------
if [ -f /opt/pytorch/bin/activate ]; then
    # shellcheck disable=SC1091
    source /opt/pytorch/bin/activate
fi
python - <<'EOF'
import torch
assert torch.cuda.is_available(), "PyTorch cannot see a GPU"
print(f"PyTorch {torch.__version__} | GPU: {torch.cuda.get_device_name(0)}")
EOF
pip install -q -r requirements.txt

# --- Caches on the instance's local NVMe disk when present (fast, ~600 GB) -----
if [ -d /opt/dlami/nvme ]; then
    sudo mkdir -p /opt/dlami/nvme/huggingface
    sudo chown "$(id -u):$(id -g)" /opt/dlami/nvme/huggingface
    export HF_HOME=/opt/dlami/nvme/huggingface
fi
echo "HF cache: ${HF_HOME:-default}"

if ! python -c "from huggingface_hub import whoami; whoami()" >/dev/null 2>&1; then
    echo "NOTE: not logged in to Hugging Face. The Svarah test set (gated) will be skipped."
    echo "      To include it: accept its terms at https://huggingface.co/datasets/ai4bharat/Svarah, then run 'hf auth login'."
fi

# --- Stage 1: LibriSpeech (punctuated targets) ----------------------------------
if [ ! -f runs/stage1/final/model.safetensors ]; then
    python train.py --stage librispeech --output_dir runs/stage1 2>&1 | tee -a logs/stage1.log
else
    echo "Stage 1 already done, skipping."
fi

# --- Stage 2: NPTEL Indian English + LibriSpeech replay ---------------------------
if [ ! -f runs/stage2/final/model.safetensors ]; then
    python train.py --stage nptel --init_model runs/stage1/final --output_dir runs/stage2 2>&1 | tee -a logs/stage2.log
else
    echo "Stage 2 already done, skipping."
fi

# --- Evaluation --------------------------------------------------------------------
python run_eval.py \
    --models base=openai/whisper-tiny.en \
             previous=dk2325/whisper-tiny-indian-accent \
             stage1=runs/stage1/final \
             final=runs/stage2/final \
    --update_readme 2>&1 | tee -a logs/eval.log

echo
echo "All done. Results: results/RESULTS.md | model: runs/stage2/final"
