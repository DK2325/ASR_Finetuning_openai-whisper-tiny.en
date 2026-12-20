"""Upload the fine-tuned model to the Hugging Face Hub with a model card.

The card is generated from results/results.json and the training summaries, so
every number on it comes from an actual evaluation run. Those files are uploaded
too (training_results/), so the numbers can be checked.

Example
    python push_to_hub.py --model_dir runs/indian_blend/final --repo_id <user>/whisper-tiny.en-indian-english --private
    python push_to_hub.py ... --dry_run      # write the card locally, upload nothing
    python push_to_hub.py ... --card_only    # update the card and training_results/, leave the weights
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import yaml
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

GITHUB_URL = "https://github.com/DK2325/ASR_Finetuning_openai-whisper-tiny.en"

# Hub dataset ids for the evaluation sets, so the Hub can index the results.
EVAL_DATASETS = {
    "librispeech_test_clean": {"type": "openslr/librispeech_asr", "name": "LibriSpeech test-clean", "config": "clean", "split": "test"},
    "librispeech_test_other": {"type": "openslr/librispeech_asr", "name": "LibriSpeech test-other", "config": "other", "split": "test"},
    # the dataset has one split; the test set is a lecture-level hold-out from it
    "nptel_test": {"type": "swastik17/nptel_109106147", "name": "NPTEL held-out lectures (Whisper-large-v2 pseudo-labels)",
                   "split": "train"},
    "svarah_test": {"type": "ai4bharat/Svarah", "name": "Svarah (two thirds of the speakers, held out)", "split": "test"},
}
EXTRA_FILES = {  # local file -> path in the model repo
    "results/results.json": "training_results/results.json",
    "results/RESULTS.md": "training_results/RESULTS.md",
    "results/confidence.json": "training_results/confidence.json",
    "runs/indian_blend/blend_summary.json": "training_results/blend_summary.json",
}


def load_json(path: str) -> dict | None:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def uses_nptel(train: dict | None) -> bool:
    return bool((train or {}).get("args", {}).get("with_nptel"))


def train_summary_path(blend: dict | None) -> str:
    """Training summary of the run whose model was released (the full run, or a pilot that beat it)."""
    tuned = (blend or {}).get("tuned", "runs/indian/final")
    return (Path(tuned).parent / "train_summary.json").as_posix()


def released_step(train: dict) -> int:
    """Step of the checkpoint that was kept, which can be earlier than the last one."""
    tail = (train.get("best_checkpoint") or "").replace("\\", "/").rsplit("checkpoint-", 1)[-1]
    return int(tail) if tail.isdigit() else train["global_steps"]


def confidence_text(confidence: dict | None) -> str:
    c = (confidence or {}).get("svarah_test")
    if not c:
        return ""
    low, high = c["range_95"]
    verdict = ("so the gain is larger than chance." if high < 0 else
               "so the gain on Indian accents is likely but **not certain**.")
    return (f"\nOn Svarah, {c['groups_better']} of {c['groups']} speaker profiles improved and {c['groups_worse']} got worse. "
            f"Resampling speakers gives a 95%\nrange of {low:+.1f} to {high:+.1f} points for the WER change, {verdict}\n")


def beats_base(results: dict | None, name: str = "svarah_test") -> bool:
    wer = (results or {}).get("sets", {}).get(name, {}).get("wer", {})
    return "base" in wer and "final" in wer and wer["final"] < wer["base"]


def metadata(repo_id: str, results: dict | None, train: dict | None) -> str:
    meta = {
        "language": "en",
        "license": "apache-2.0",
        "base_model": "openai/whisper-tiny.en",
        "pipeline_tag": "automatic-speech-recognition",
        "library_name": "transformers",
        "tags": ["whisper", "asr", "indian-english", "accent-adaptation"],
        "datasets": ["openslr/librispeech_asr"] + (["swastik17/nptel_109106147"] if uses_nptel(train) else []),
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


def model_card(repo_id: str, results: dict | None, train: dict | None, blend: dict | None,
               confidence: dict | None = None) -> str:
    table = "_No evaluation results found. Run `run_eval.py` first._"
    if results and "final" in results["models"]:
        labels = [l for l in ("base", "final") if l in results["models"]]
        rows = ["| Test set | Clips | " + " | ".join(labels) + " |", "|---|---:|" + "---:|" * len(labels)]
        for r in results["sets"].values():
            if "error" not in r:
                rows.append(f"| {r['description']} | {r['clips']:,} | "
                            + " | ".join(f"{100 * r['wer'][l]:.2f}%" for l in labels) + " |")
        table = "\n".join(rows)

    s = train or {}
    opts = s.get("args", {})
    training = "(no training summary found)"
    if s:
        training = (f"{s['train_clips']:,} clips, {s['global_steps']:,} steps, {s['train_minutes']} min on {s['gpu']} "
                    f"({s.get('precision', 'mixed precision')}), learning rate {opts.get('lr')}.")
        step = released_step(s)
        if step < s["global_steps"]:
            seen = step * opts.get("batch_size", 0) * opts.get("grad_accum", 1)
            training += f"\nThe best checkpoint was step {step}, so the released weights were trained on {seen:,} clips."
        before, best = s.get("validation_wer_before"), s.get("validation_wer_best")
        if before and best:
            training += "\nValidation WER: " + ", ".join(
                f"{name} {100 * before[name]:.2f}% -> {100 * best[name]:.2f}%" for name in best if name in before) + "."
    nptel = ("\n- **NPTEL lectures** (`swastik17/nptel_109106147`), one course. Its transcripts were written by Whisper\n"
             "  large-v2, so they contain that model's mistakes." if uses_nptel(train) else "")
    share = (blend or {}).get("share_of_tuned")
    blend_text = ""
    if share is not None and share < 1:
        blend_text = (f"\nThe released weights are an average: {share:.0%} fine-tuned model, {1 - share:.0%} original model. "
                      "The share was\nchosen on the Svarah dev speakers.\n")

    return metadata(repo_id, results, train) + f"""
# whisper-tiny.en fine-tuned for Indian English

[`openai/whisper-tiny.en`](https://huggingface.co/openai/whisper-tiny.en) (39M parameters) fine-tuned on:

- **Common Voice 26.0, South Asian English** (India, Pakistan, Sri Lanka): volunteer-checked read sentences,
  at most {opts.get('max_per_speaker', 500)} clips per speaker.{nptel}
- **LibriSpeech** clips equal to {opts.get('replay_fraction', 0.15):.0%} of the rest, with LibriSpeech-PC punctuation, so that
  general English is not forgotten.

Code and evaluation scripts: {GITHUB_URL}

## Results

WER on normalised text (Whisper English normaliser applied to predictions and references).
`base` is the original `openai/whisper-tiny.en`; `final` is this model. Same clips for both.
Svarah (human transcripts) is the accent benchmark. A third of its clips chose the checkpoint and the settings;
the score below is from the other speakers, so it is not comparable with published full-set scores. The NPTEL row
measures agreement with Whisper-large-v2 pseudo-labels, not accuracy. Clips over 30 s are excluded.
Raw numbers: `training_results/` in this repository.

{table}
{confidence_text(confidence)}
## Training

{training}

Full fine-tuning (encoder and decoder), AdamW, warm-up and linear decay, SpecAugment, greedy decoding for evaluation.
The checkpoint with the best WER on the Svarah dev speakers is kept.
{blend_text}
## Usage

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="{repo_id}", chunk_length_s=30)
print(asr("audio.wav")["text"])
```

## Limitations

- Most training audio is read aloud, so natural conversation is less well covered.
- The Common Voice accent label is chosen by the speakers themselves and also covers Pakistan and Sri Lanka.
- whisper-tiny is the smallest Whisper model; larger models are considerably more accurate.
- English only. Not evaluated on noisy or code-switched (Hinglish) speech.

## Data and licences

- LibriSpeech: CC BY 4.0. LibriSpeech-PC (OpenSLR SLR145): CC BY 4.0.
- Common Voice 26.0 South Asian English: CC0-1.0, https://mozilladatacollective.com/datasets/cmrt70sar001umm07jwxzhw89
- Svarah (AI4Bharat, CC BY 4.0): used for model selection and evaluation, never for training.
- NPTEL lectures via `swastik17/nptel_109106147`; check the dataset page for its terms.
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_dir", default="runs/indian_blend/final")
    p.add_argument("--repo_id", required=True, help="e.g. your-username/whisper-tiny.en-indian-english")
    p.add_argument("--results", default="results/results.json")
    p.add_argument("--private", action="store_true", help="Create the repo as private (recommended for a first upload).")
    p.add_argument("--dry_run", action="store_true", help="Write the model card locally, upload nothing.")
    p.add_argument("--only_if_better", action="store_true",
                   help="Upload only if the model beats the original on the Svarah test speakers.")
    p.add_argument("--card_only", action="store_true",
                   help="Update the card and training_results/ of an existing repo without uploading weights.")
    args = p.parse_args()

    if args.only_if_better and not beats_base(load_json(args.results)):
        print("Not uploaded: the model does not beat the original on the Svarah test speakers.")
        return

    blend = load_json("runs/indian_blend/blend_summary.json")
    train_summary = train_summary_path(blend)
    card = model_card(
        args.repo_id,
        load_json(args.results),
        load_json(train_summary),
        blend,
        load_json("results/confidence.json"),
    )
    extra = {src: dest for src, dest in {**EXTRA_FILES, train_summary: "training_results/train_summary.json"}.items()
             if Path(src).exists()}

    if args.card_only and not args.dry_run:
        api = HfApi()
        ops = [CommitOperationAdd("README.md", card.encode("utf-8"))]
        ops += [CommitOperationAdd(dest, src) for src, dest in extra.items()]
        stale = [f for f in api.list_repo_files(args.repo_id)
                 if f.startswith("training_results/") and f not in extra.values()]
        ops += [CommitOperationDelete(f) for f in stale]
        api.create_commit(args.repo_id, operations=ops, commit_message="Update model card and training results")
        print(f"Card updated: https://huggingface.co/{args.repo_id}" + (f" | removed {stale}" if stale else ""))
        return

    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp) / "model"
        shutil.copytree(args.model_dir, staging,
                        ignore=shutil.ignore_patterns("checkpoint-*", "optimizer.pt", "scheduler.pt", "rng_state*", "training_args.bin"))
        (staging / "README.md").write_text(card, encoding="utf-8")
        for src, dest in extra.items():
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
