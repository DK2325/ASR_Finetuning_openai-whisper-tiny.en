#!/usr/bin/env bash
# End-to-end run on an AWS GPU instance (Deep Learning AMI with PyTorch).
#
#   bash scripts/aws_train.sh setup        # once: Python environment + packages
#   source ~/asr-venv/bin/activate && hf auth login
#   SHUTDOWN=1 HF_REPO=<user>/<model-name> bash scripts/aws_train.sh
#
# SHUTDOWN=1  stop the instance when the script ends, also if it fails.
# HF_REPO     if set, upload the final model to this Hub repo as *private* at the end
#             (make it public yourself after checking the results).
#
# Safe to re-run: finished stages are skipped and an interrupted stage resumes from
# its last checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="$HOME/asr-venv"

# A Python that already has a CUDA build of PyTorch (the Deep Learning AMI ships one).
find_torch_python() {
    for py in /opt/pytorch/bin/python /opt/conda/envs/pytorch/bin/python python3; do
        if command -v "$py" >/dev/null 2>&1 && "$py" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
            echo "$py"
            return 0
        fi
    done
    return 1
}

setup_env() {
    if [ ! -x "$VENV/bin/python" ]; then
        if torch_python="$(find_torch_python)"; then
            "$torch_python" -m venv "$VENV"
            # A venv made from another venv does not see that venv's packages (not even with
            # --system-site-packages), so point ours at the AMI's PyTorch environment explicitly.
            ami_site="$("$torch_python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
            our_site="$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
            echo "$ami_site" > "$our_site/ami-pytorch.pth"
            echo "Using the AMI's PyTorch from $ami_site"
        else
            echo "No CUDA PyTorch found on this machine; pip will install one (several GB)."
            python3 -m venv "$VENV"
        fi
    fi
    # shellcheck disable=SC1091
    source "$VENV/bin/activate"
    python -m pip install -q --upgrade pip
    python -m pip install -q -r requirements.txt
    python - <<'EOF'
import torch
assert torch.cuda.is_available(), "PyTorch cannot see a GPU"
print(f"PyTorch {torch.__version__} ({torch.__file__}) | GPU: {torch.cuda.get_device_name(0)}")
EOF
}

if [ "${1:-}" = "setup" ]; then
    setup_env
    echo
    echo "Environment ready. Next: source $VENV/bin/activate && hf auth login"
    exit 0
fi

if [ "${SHUTDOWN:-0}" = "1" ]; then
    trap 'echo "Stopping the instance in 1 minute (cancel with: sudo shutdown -c)"; sudo shutdown -h +1' EXIT
fi

mkdir -p logs
setup_env

# Dataset and model downloads go to the instance's local NVMe disk when there is one.
# Only the caches move: the Hugging Face login token stays where `hf auth login` put it.
if [ -d /opt/dlami/nvme ]; then
    sudo mkdir -p /opt/dlami/nvme/hf
    sudo chown "$(id -u):$(id -g)" /opt/dlami/nvme/hf
    export HF_HUB_CACHE=/opt/dlami/nvme/hf/hub
    export HF_DATASETS_CACHE=/opt/dlami/nvme/hf/datasets
    mkdir -p "$HF_HUB_CACHE" "$HF_DATASETS_CACHE"
fi
echo "Dataset cache: ${HF_DATASETS_CACHE:-default}"
df -h "${HF_DATASETS_CACHE:-$HOME}" | tail -1

if python -c "from huggingface_hub import whoami; print('Hugging Face user:', whoami()['name'])" 2>/dev/null; then
    :
else
    echo "NOTE: not logged in to Hugging Face. Svarah (gated) will be skipped and nothing can be uploaded."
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

# --- Evaluation (from a clean results folder, so no number from an older run survives) ---
rm -rf results
python run_eval.py \
    --models base=openai/whisper-tiny.en \
             previous=dk2325/whisper-tiny-indian-accent \
             stage1=runs/stage1/final \
             final=runs/stage2/final \
    --update_readme 2>&1 | tee -a logs/eval.log

# --- Optional upload (private) -------------------------------------------------------
if [ -n "${HF_REPO:-}" ]; then
    python push_to_hub.py --model_dir runs/stage2/final --repo_id "$HF_REPO" --private 2>&1 | tee -a logs/upload.log
fi

echo
echo "All done. Results: results/RESULTS.md | model: runs/stage2/final"
