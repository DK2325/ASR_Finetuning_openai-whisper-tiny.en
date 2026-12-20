"""Evaluate one or more Whisper models on the benchmark sets.

All models see exactly the same clips, and WER is computed on normalised text
(see asr/metrics.py), so the numbers are directly comparable.

Clips longer than 30 s are excluded (Whisper's input window); the count is
reported per set.

Example
    python run_eval.py --models base=openai/whisper-tiny.en final=runs/indian_blend/final --update_readme
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from asr.data import EVAL_SET_DESCRIPTIONS, EVAL_SETS, MAX_AUDIO_SECONDS, SAMPLING_RATE
from asr.metrics import normalized_wer

README_START = "<!-- RESULTS:START -->"
README_END = "<!-- RESULTS:END -->"


def default_workers() -> int:
    return 0 if os.name == "nt" else max(0, min(14, (os.cpu_count() or 2) - 2))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["base=openai/whisper-tiny.en", "final=runs/indian_blend/final"],
                   help="label=model pairs (Hub id or local folder).")
    p.add_argument("--sets", nargs="+", default=list(EVAL_SETS), choices=list(EVAL_SETS))
    p.add_argument("--processor", default="openai/whisper-tiny.en")
    p.add_argument("--max_samples", type=int, default=0, help="Clips per set (0 = all).")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--out_dir", default="results")
    p.add_argument("--update_readme", action="store_true", help="Write the results table into README.md.")
    args = p.parse_args()
    if args.workers is None:
        args.workers = default_workers()
    return args


class EvalCollator:
    def __init__(self, processor):
        self.processor = processor
        self.max_len = int(MAX_AUDIO_SECONDS * SAMPLING_RATE)

    def __call__(self, rows):
        kept = [r for r in rows if len(r["audio"]["array"]) <= self.max_len]
        excluded = len(rows) - len(kept)
        seconds = sum(len(r["audio"]["array"]) for r in kept) / SAMPLING_RATE
        feats = None
        if kept:
            feats = self.processor.feature_extractor(
                [r["audio"]["array"] for r in kept], sampling_rate=SAMPLING_RATE, return_tensors="pt"
            ).input_features
        return feats, [r["text"] for r in kept], excluded, seconds


def evaluate_set(name, models, processor, args, device, dtype):
    ds = EVAL_SETS[name]()
    if args.max_samples and args.max_samples < len(ds):
        ds = ds.shuffle(seed=0).select(range(args.max_samples))

    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers,
                        collate_fn=EvalCollator(processor))
    refs, preds = [], {label: [] for label in models}
    excluded, seconds = 0, 0.0
    for feats, texts, n_excl, secs in tqdm(loader, desc=name):
        excluded += n_excl
        seconds += secs
        if feats is None:
            continue
        refs.extend(texts)
        feats = feats.to(device, dtype)
        for label, model in models.items():
            with torch.inference_mode():
                ids = model.generate(feats, max_new_tokens=220)
            preds[label].extend(s.strip() for s in processor.batch_decode(ids, skip_special_tokens=True))

    tok = processor.tokenizer
    out = Path(args.out_dir) / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for i, ref in enumerate(refs):
            f.write(json.dumps({"reference": ref, **{l: preds[l][i] for l in models}}, ensure_ascii=False) + "\n")

    return {
        "description": EVAL_SET_DESCRIPTIONS[name],
        "clips": len(refs),
        "hours": round(seconds / 3600, 2),
        "excluded_over_30s": excluded,
        "wer": {label: round(normalized_wer(preds[label], refs, tok), 4) for label in models},
    }


def results_markdown(results: dict) -> str:
    labels = list(results["models"])
    lines = [
        "WER on normalised text (lower is better). Same clips for every model.",
        "",
        "| Test set | Clips | " + " | ".join(f"`{l}`" for l in labels) + " |",
        "|---|---:|" + "---:|" * len(labels),
    ]
    for name, r in results["sets"].items():
        if "error" in r:
            lines.append(f"| {r['description']} | - | " + " | ".join("skipped" for _ in labels) + " |")
            continue
        cells = [f"{100 * r['wer'][l]:.2f}%" if l in r["wer"] else "-" for l in labels]
        lines.append(f"| {r['description']} | {r['clips']:,} | " + " | ".join(cells) + " |")

    if "base" in labels and "final" in labels:
        lines += ["", "Relative WER change of `final` vs `base`:", ""]
        for name, r in results["sets"].items():
            if "error" not in r and "base" in r["wer"] and "final" in r["wer"] and r["wer"]["base"]:
                rel = (r["wer"]["final"] - r["wer"]["base"]) / r["wer"]["base"] * 100
                lines.append(f"- {r['description']}: {rel:+.1f}%")

    lines += ["", "Models: " + ", ".join(f"`{l}` = {src}" for l, src in results["models"].items())]
    skipped = [f"{r['description']}: {r['error']}" for r in results["sets"].values() if "error" in r]
    if skipped:
        lines += ["", "Skipped: " + "; ".join(skipped)]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    processor = WhisperProcessor.from_pretrained(args.processor)
    requested = dict(m.split("=", 1) for m in args.models)
    models, sources = {}, {}
    for label, src in requested.items():
        print(f"Loading {label}: {src}")
        try:
            models[label] = WhisperForConditionalGeneration.from_pretrained(src).to(device=device, dtype=dtype).eval()
            sources[label] = src
        except Exception as err:  # e.g. a Hub repo that is private or gone: evaluate the others
            print(f"Skipping model {label}: {type(err).__name__}: {err}")
    if not models:
        raise SystemExit("No model could be loaded.")

    out = Path(args.out_dir)
    previous_file = out / "results.json"
    results = {"models": sources, "sets": {}}
    if previous_file.exists():
        previous = json.loads(previous_file.read_text())
        if previous.get("models") == sources:  # same models: keep sets not re-run now
            results["sets"] = previous.get("sets", {})
    for name in args.sets:
        try:
            results["sets"][name] = evaluate_set(name, models, processor, args, device, dtype)
        except Exception as err:  # e.g. gated dataset without access: report it, keep going
            print(f"Skipping {name}: {type(err).__name__}: {err}")
            results["sets"][name] = {"description": EVAL_SET_DESCRIPTIONS[name], "error": type(err).__name__}
        print(json.dumps(results["sets"][name], indent=2))

    out.mkdir(parents=True, exist_ok=True)
    results["sets"] = {n: results["sets"][n] for n in EVAL_SETS if n in results["sets"]}  # fixed order
    previous_file.write_text(json.dumps(results, indent=2))
    table = results_markdown(results)
    (out / "RESULTS.md").write_text("# Results\n\n" + table + "\n", encoding="utf-8")
    print("\n" + table)

    if args.update_readme:
        readme = Path("README.md")
        text = readme.read_text(encoding="utf-8")
        start, end = text.find(README_START), text.find(README_END)
        if start == -1 or end == -1:
            print("README.md has no results markers; not updated.")
        else:
            text = text[: start + len(README_START)] + "\n" + table + "\n" + text[end:]
            readme.write_text(text, encoding="utf-8")
            print("README.md results updated.")


if __name__ == "__main__":
    main()
