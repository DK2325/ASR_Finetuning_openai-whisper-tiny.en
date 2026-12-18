"""Upload the fine-tuned model to the Hugging Face Hub with a model card.

The card is generated from results/results.json and the training summaries, so
every number on it comes from an actual evaluation run. Those files are uploaded
too (training_results/), so the numbers can be checked.

Example
    python push_to_hub.py --model_dir runs/stage2/final --repo_id <user>/whisper-tiny.en-indian-english --private
    python push_to_hub.py ... --dry_run      # write the card locally, upload nothing
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import yaml
from huggingface_hub import HfApi

GITHUB_URL = "https://github.com/DK2325/ASR_Finetuning_openai-whisper-tiny.en"

# Hub dataset ids for the evaluation sets, so the Hub can index the results.
EVAL_DATASETS = {
    "librispeech_test_clean": {"type": "openslr/librispeech_asr", "name": "LibriSpeech test-clean", "config": "clean", "split": "test"},
    "librispeech_test_other": {"type": "openslr/librispeech_asr", "name": "LibriSpeech test-other", "config": "other", "split": "test"},
    # the dataset has one split; the test set is a lecture-level hold-out from it
    "nptel_test": {"type": "swastik17/nptel_109106147", "name": "NPTEL held-out lectures (Whisper-large-v2 pseudo-labels)",
                   "split": "train"},
    "svarah": {"type": "ai4bharat/Svarah", "name": "Svarah", "split": "test"},
}
EXTRA_FILES = {  # local file -> path in the model repo
    "results/results.json": "training_results/results.json",
    "results/RESULTS.md": "training_results/RESULTS.md",
    "runs/stage1/train_summary.json": "training_results/stage1_train_summary.json",
    "runs/stage2/train_summary.json": "training_results/stage2_train_summary.json",
}


def load_json(path: str) -> dict | None:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def metadata(repo_id: str, results: dict | None) -> str:
    meta = {
        "language": "en",
        "license": "apache-2.0",
        "base_model": "openai/whisper-tiny.en",
        "pipeline_tag": "automatic-speech-recognition",
        "library_name": "transformers",
        "tags": ["whisper", "asr", "indian-english", "accent-adaptation"],
        "datasets": ["openslr/librispeech_asr", "swastik17/nptel_109106147"],
        "metrics": ["wer"],
    }
    entries = []
    for name, r in (results or {}).get("sets", {}).items():
        if "error" in r or "final" not in r.get("wer", {}) or name not in EVAL_DATASETS:
            continue
        entries.append({
            "task": {"type": "automatic-speech-recognition", "name": "Speech Recognition"},
            "dataset": EVAL_DATASETS[name],
            "metrics": [{"type": "wer", "value": round(100 * r["wer"]["final"], 2), "name": "WER (normalised)"}],
        })
    if entries:
        meta["model-index"] = [{"name": repo_id.split("/")[-1], "results": entries}]
    return "---\n" + yaml.safe_dump(meta, sort_keys=False, allow_unicode=True) + "---\n"


def model_card(repo_id: str, results: dict | None, stage1: dict | None, stage2: dict | None) -> str:
    table = "_No evaluation results found. Run `run_eval.py` first._"
    if results and "final" in results["models"]:
        labels = [l for l in ("base", "final") if l in results["models"]]
        rows = ["| Test set | Clips | " + " | ".join(labels) + " |", "|---|---:|" + "---:|" * len(labels)]
        for r in results["sets"].values():
            if "error" not in r:
                rows.append(f"| {r['description']} | {r['clips']:,} | "
                            + " | ".join(f"{100 * r['wer'][l]:.2f}%" for l in labels) + " |")
        table = "\n".join(rows)

    def stage_line(s: dict | None, label: str) -> str:
        if not s:
            return f"- {label}: (no training summary found)"
        line = f"- {label}: {s['train_clips']:,} clips, {s['global_steps']:,} steps, {s['train_minutes']} min on {s['gpu']}"
        before, best = s.get("validation_wer_before"), s.get("validation_wer_best")
        if before and best:
            line += "; validation WER " + ", ".join(
                f"{name} {100 * before[name]:.2f}% -> {100 * best[name]:.2f}%" for name in best if name in before)
        return line

    stage1_split = (stage1 or {}).get("args", {}).get("train_split", "train.other.500").replace(".", "-")
    replay = (stage2 or {}).get("args", {}).get("replay_fraction", 0.2)

    return metadata(repo_id, results) + f"""
# whisper-tiny.en fine-tuned for Indian English

[`openai/whisper-tiny.en`](https://huggingface.co/openai/whisper-tiny.en) (39M parameters) fine-tuned in two stages:

1. **General English**: LibriSpeech `{stage1_split}` with LibriSpeech-PC targets
   (punctuation and capitalisation restored), so the model still writes readable sentences.
2. **Indian-English adaptation**: NPTEL lecture audio (`swastik17/nptel_109106147`), with
   LibriSpeech clips equal to {replay:.0%} of the NPTEL set mixed back in to limit forgetting.
   The NPTEL transcripts were generated by Whisper large-v2, so this stage distils large-v2's
   output on Indian-accented speech into the tiny model.

Code, training logs and evaluation scripts: {GITHUB_URL}

## Results

WER on normalised text (Whisper English normaliser applied to predictions and references).
`base` is the original `openai/whisper-tiny.en`; `final` is this model. Same clips for both.
Svarah (human transcripts, unseen speakers) is the accent benchmark; the NPTEL row measures
agreement with Whisper-large-v2 pseudo-labels, not accuracy. Clips over 30 s are excluded.
Raw numbers: `training_results/` in this repository.

{table}

## Training

{stage_line(stage1, "Stage 1 (LibriSpeech)")}
{stage_line(stage2, "Stage 2 (NPTEL + replay)")}

Full fine-tuning (encoder and decoder), AdamW, linear decay with warm-up, bf16,
greedy decoding for evaluation. The checkpoint with the best validation WER is kept.

## Usage

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="{repo_id}", chunk_length_s=30)
print(asr("audio.wav")["text"])
```

## Limitations

- The NPTEL data comes from a **single course** with a small number of lecturers, and its
  transcripts are Whisper-large-v2 output, so its errors are learned too. The NPTEL test set
  holds out whole lecture videos but shares speakers with training; Svarah (117 unseen speakers,
  human transcripts) is the measure of accent generalisation.
- whisper-tiny is the smallest Whisper model; larger models are considerably more accurate.
- English only. Not evaluated on noisy, conversational or code-switched (Hinglish) speech.

## Data and licences

- LibriSpeech: CC BY 4.0. LibriSpeech-PC (OpenSLR SLR145): CC BY 4.0.
- NPTEL lectures via `swastik17/nptel_109106147`; check the dataset page for its terms.
- Svarah (AI4Bharat, CC BY 4.0): used for evaluation only.
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_dir", default="runs/stage2/final")
    p.add_argument("--repo_id", required=True, help="e.g. your-username/whisper-tiny.en-indian-english")
    p.add_argument("--results", default="results/results.json")
    p.add_argument("--private", action="store_true", help="Create the repo as private (recommended for a first upload).")
    p.add_argument("--dry_run", action="store_true", help="Write the model card locally, upload nothing.")
    args = p.parse_args()

    card = model_card(
        args.repo_id,
        load_json(args.results),
        load_json("runs/stage1/train_summary.json"),
        load_json("runs/stage2/train_summary.json"),
    )

    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp) / "model"
        shutil.copytree(args.model_dir, staging,
                        ignore=shutil.ignore_patterns("checkpoint-*", "optimizer.pt", "scheduler.pt", "rng_state*", "training_args.bin"))
        (staging / "README.md").write_text(card, encoding="utf-8")
        for src, dest in EXTRA_FILES.items():
            if Path(src).exists():
                (staging / dest).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src, staging / dest)

        if args.dry_run:
            preview = Path("results") / "model_card_preview.md"
            preview.parent.mkdir(exist_ok=True)
            preview.write_text(card, encoding="utf-8")
            print(f"Dry run: model card written to {preview}. Files that would be uploaded:")
            for f in sorted(staging.rglob("*")):
                if f.is_file():
                    print("  ", f.relative_to(staging).as_posix())
            return

        api = HfApi()
        api.create_repo(args.repo_id, private=args.private, exist_ok=True)
        api.upload_folder(folder_path=str(staging), repo_id=args.repo_id,
                          commit_message="Upload fine-tuned model, model card and evaluation results")
        print(f"Uploaded{' (private)' if args.private else ''}: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
