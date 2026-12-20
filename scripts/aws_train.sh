#!/usr/bin/env bash
# End-to-end run on an AWS GPU instance (Deep Learning AMI with PyTorch).
#
#   bash scripts/aws_train.sh setup        # once: Python environment + packages
#   source ~/asr-venv/bin/activate && hf auth login
#   SHUTDOWN=1 HF_REPO=<user>/<model-name> bash scripts/aws_train.sh
#
# It asks for a Mozilla Data Collective API key (or set MDC_API_KEY); see asr/common_voice.py.
#
# Steps: data -> three short pilot runs -> full run with the best pilot's settings -> pick the
# best of the full run, the pilots and their weight blends with the original model ->
# evaluation -> upload. It stops after the pilots when none of
# them beats the original model on Indian accents, so no GPU time is spent on a losing recipe.
#
# SHUTDOWN=1  stop the instance when the script ends, also if it fails.
# HF_REPO     upload the final model to this Hub repo as *private* at the end, but only if it
#             beats the original model on the Svarah test speakers.
#
# Safe to re-run: finished steps are skipped and an interrupted one resumes from its last
# checkpoint.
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

STOP_AFTER=30   # minutes to fix a missing key or login before the machine stops
finish() {
    echo
    echo "The machine stops in $STOP_AFTER minutes (cancel with: sudo shutdown -c)"
    sudo shutdown -c 2>/dev/null || true
    sudo shutdown -h "+$STOP_AFTER"
}
if [ "${SHUTDOWN:-0}" = "1" ]; then
    trap finish EXIT
    sudo shutdown -c 2>/dev/null || true
    sudo shutdown -h +480       # hard limit in case something hangs
fi

mkdir -p logs
setup_env

# --- Disk: downloads go to the instance's own NVMe disk when there is one ------------
# It is wiped whenever the instance stops, so it may need formatting again. Only an unused
# instance-store disk without any file system is ever formatted.
FAST=/opt/dlami/nvme
if ! mountpoint -q "$FAST"; then
    disk="$(lsblk -dnpo NAME,MODEL | awk '/Instance Storage/ && !found {print $1; found=1}')"
    if [ -n "$disk" ] && [ -z "$(lsblk -no MOUNTPOINT "$disk" | tr -d '[:space:]')" ]; then
        sudo blkid "$disk" >/dev/null || sudo mkfs.xfs -q "$disk"
        sudo mkdir -p "$FAST"
        sudo mount "$disk" "$FAST" || echo "Could not mount $disk; using the main disk."
    fi
fi
# Only the caches move: the Hugging Face login token stays where `hf auth login` put it.
if mountpoint -q "$FAST"; then
    sudo mkdir -p "$FAST/hf"
    sudo chown "$(id -u):$(id -g)" "$FAST/hf"
    export HF_HUB_CACHE="$FAST/hf/hub" HF_DATASETS_CACHE="$FAST/hf/datasets"
    mkdir -p "$HF_HUB_CACHE" "$HF_DATASETS_CACHE"
fi
echo "Dataset cache: ${HF_DATASETS_CACHE:-default}"
df -h "${HF_DATASETS_CACHE:-$HOME}" | tail -1

# --- Access checks, before anything expensive ------------------------------------------
python - <<'EOF'
from huggingface_hub import HfApi, auth_check
from asr.data import SVARAH_REPO
try:
    print("Hugging Face user:", HfApi().whoami()["name"])
    auth_check(SVARAH_REPO, repo_type="dataset")
except Exception as err:
    raise SystemExit(f"Svarah is needed to choose checkpoints, but is not accessible ({type(err).__name__}). Accept its "
                     f"terms at https://huggingface.co/datasets/{SVARAH_REPO} and run: hf auth login")
EOF
CV_DIR="$(python -c 'from asr.common_voice import data_dir; print(data_dir())')"
if [ ! -f "$CV_DIR/test.jsonl" ] && [ -z "${MDC_API_KEY:-}" ]; then
    read -rsp "Paste your Mozilla Data Collective API key (it stays hidden), then press Enter: " -t 900 MDC_API_KEY || true
    echo
    export MDC_API_KEY
fi

# --- Data -----------------------------------------------------------------------------
python -m asr.common_voice 2>&1 | tee -a logs/data.log
unset MDC_API_KEY
STOP_AFTER=5

# --- Pilots: 400 steps each, 25,600 clips --------------------------------------------------
pilot() {
    local out="runs/pilot_$1"; shift
    if [ -f "$out/train_summary.json" ]; then echo "$out already done, skipping."; return; fi
    python train.py --stage indian --epochs 1 --max_train_samples 25600 --warmup_steps 50 --eval_steps 200 \
        --output_dir "$out" "$@" 2>&1 | tee -a "logs/$(basename "$out").log"
}
pilot gentle --lr 1e-5
pilot faster --lr 3e-5
pilot nptel  --lr 1e-5 --with_nptel
if ! BEST="$(python select_pilot.py runs/pilot_gentle runs/pilot_faster runs/pilot_nptel)"; then
    echo "Stopping before the full run."
    exit 1
fi

# --- Full run ---------------------------------------------------------------------------
if [ ! -f runs/indian/train_summary.json ]; then
    echo "Full run with: $BEST"
    # shellcheck disable=SC2086  # BEST holds several options
    python train.py --stage indian $BEST --output_dir runs/indian 2>&1 | tee -a logs/indian.log
else
    echo "Full run already done, skipping."
fi
if [ ! -f runs/indian_blend/blend_summary.json ]; then
    python blend.py --tuned runs/indian/final --out runs/indian_blend 2>&1 | tee -a logs/blend.log
fi

# --- Evaluation (clean results folder; earlier results are kept under another name) ---------
if [ -d results ]; then mv results "results_before_$(date +%Y%m%d_%H%M%S)"; fi
MODELS=(base=openai/whisper-tiny.en previous=dk2325/whisper-tiny-indian-accent)
if [ -f runs/stage1/final/model.safetensors ]; then MODELS+=(audiobooks=runs/stage1/final); fi
python run_eval.py --models "${MODELS[@]}" final=runs/indian_blend/final --update_readme 2>&1 | tee -a logs/eval.log
python confidence.py 2>&1 | tee -a logs/eval.log

# --- Optional upload (private) -------------------------------------------------------------
if [ -n "${HF_REPO:-}" ]; then
    python push_to_hub.py --model_dir runs/indian_blend/final --repo_id "$HF_REPO" --private --only_if_better 2>&1 | tee -a logs/upload.log
fi
STOP_AFTER=15

echo
echo "All done. Results: results/RESULTS.md | model: runs/indian_blend/final"
