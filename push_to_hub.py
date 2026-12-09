"""Upload the fine-tuned model to the Hugging Face Hub with a model card.

The card is generated from results/results.json and the training summaries, so
every number on it comes from an actual evaluation run.

Example
    python push_to_hub.py --model_dir runs/stage2/final --repo_id <user>/whisper-tiny.en-indian-english
    python push_to_hub.py ... --dry_run      # write the card locally, upload nothing
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

GITHUB_URL = "https://github.com/DK2325/ASR_Finetuning_openai-whisper-tiny.en"


def load_json(path: str) -> dict | None:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def model_card(repo_id: str, results: dict | None, stage1: dict | None, stage2: dict | None) -> str:
    model_index = []
    table = "_No evaluation results found. Run `run_eval.py` first._"
    if results and "final" in results["models"]:
        labels = [l for l in ("base", "final") if l in results["models"]]
        rows = ["| Test set | Clips | " + " | ".join(labels) + " |", "|---|---:|" + "---:|" * len(labels)]
        for name, r in results["sets"].items():
            if "error" in r:
                continue
            rows.append(f"| {r['description']} | {r['clips']:,} | "
                        + " | ".join(f"{100 * r['wer'][l]:.2f}%" for l in labels) + " |")
            model_index.append(
                f"      - task: {{type: automatic-speech-recognition}}\n"
                f"        dataset: {{name: \"{r['description']}\", type: {name}}}\n"
                f"        metrics:\n"
                f"          - {{type: wer, value: {100 * r['wer']['final']:.2f}, name: WER (normalised)}}"
            )
        table = "\n".join(rows)

    def stage_line(s: dict | None, label: str) -> str:
        if not s:
            return f"- {label}: (no training summary found)"
        line = f"- {label}: {s['train_clips']:,} clips, {s['global_steps']:,} steps on {s['gpu']}"
        if s.get("validation_wer_before") is not None:
            line += f"; validation WER {s['validation_wer_before']:.4f} -> {s['validation_wer_best']:.4f}"
        return line

    replay = (stage2 or {}).get("args", {}).get("replay_fraction", 0.2)

    index_yaml = ""
    if model_index:
        index_yaml = (f"model-index:\n  - name: {repo_id.split('/')[-1]}\n    results:\n" + "\n".join(model_index) + "\n")

    return f"""---
language: en
license: apache-2.0
base_model: openai/whisper-tiny.en
pipeline_tag: automatic-speech-recognition
library_name: transformers
tags: [whisper, asr, indian-english, accent-adaptation]
datasets: [openslr/librispeech_asr, swastik17/nptel_109106147]
metrics: [wer]
{index_yaml}---

# whisper-tiny.en fine-tuned for Indian English

[`openai/whisper-tiny.en`](https://huggingface.co/openai/whisper-tiny.en) (39M parameters) fine-tuned in two stages:

1. **General English**: LibriSpeech `train-other-500` with LibriSpeech-PC targets
   (punctuation and capitalisation restored), so the model still writes readable sentences.
2. **Indian-English adaptation**: NPTEL lecture audio (`swastik17/nptel_109106147`), with
   LibriSpeech clips equal to {replay:.0%} of the NPTEL set mixed back in to limit forgetting.

Code, training logs and evaluation scripts: {GITHUB_URL}

## Results

WER on normalised text (Whisper English normaliser applied to predictions and references).
`base` is the original `openai/whisper-tiny.en`; `final` is this model. Same clips for both.

{table}

## Training

{stage_line(stage1, "Stage 1 (LibriSpeech)")}
{stage_line(stage2, "Stage 2 (NPTEL + replay)")}

Full fine-tuning (encoder and decoder), AdamW, linear decay with warm-up, bf16,
greedy decoding for evaluation. The best checkpoint by validation WER is kept.

## Usage

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="{repo_id}", chunk_length_s=30)
print(asr("audio.wav")["text"])
```

## Limitations

- The NPTEL data comes from a **single course** with a small number of lecturers. The
  NPTEL test set holds out whole lecture videos but shares speakers with training; the
  Svarah test set (117 unseen speakers) is the better measure of accent generalisation.
- whisper-tiny is the smallest Whisper model; larger models are considerably more accurate.
- English only. Not evaluated on noisy, conversational or code-switched (Hinglish) speech.

## Data and licences

- LibriSpeech: CC BY 4.0. LibriSpeech-PC (OpenSLR SLR145): CC BY 4.0.
- NPTEL lectures via `swastik17/nptel_109106147`; check the dataset page for its terms.
- Svarah (AI4Bharat): used for evaluation only.
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_dir", default="runs/stage2/final")
    p.add_argument("--repo_id", required=True, help="e.g. your-username/whisper-tiny.en-indian-english")
    p.add_argument("--results", default="results/results.json")
    p.add_argument("--private", action="store_true")
    p.add_argument("--dry_run", action="store_true", help="Write README.md into a local folder, upload nothing.")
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

        if args.dry_run:
            dest = Path("results") / "model_card_preview.md"
            dest.parent.mkdir(exist_ok=True)
            dest.write_text(card, encoding="utf-8")
            print(f"Dry run: model card written to {dest}. Files that would be uploaded:")
            for f in sorted(staging.iterdir()):
                print("  ", f.name)
            return

        api = HfApi()
        api.create_repo(args.repo_id, private=args.private, exist_ok=True)
        api.upload_folder(folder_path=str(staging), repo_id=args.repo_id,
                          commit_message="Upload fine-tuned model and model card")
        print(f"Uploaded: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
