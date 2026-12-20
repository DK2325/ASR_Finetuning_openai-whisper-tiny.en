"""How sure are we that `final` really beats `base`?

Resamples the test clips many times (paired bootstrap) and reports the 95% range of the WER
difference. A range that includes 0 means the difference could still be chance.

Clips from one person are not independent, so whole speakers are resampled where speakers are
known: Svarah (by speaker profile) and Common Voice (when its data is on this machine). The other
sets are resampled by clip, which makes their ranges somewhat too narrow.

    python confidence.py        # after run_eval.py; reads results/predictions, writes results/confidence.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jiwer
import numpy as np
from transformers import WhisperTokenizer

from asr.data import load_svarah


def clip_counts(reference: str, prediction: str, normalize) -> tuple[int, int]:
    """(errors, reference words) after normalisation; (0, 0) when the reference is empty."""
    ref = normalize(reference)
    if not ref.strip():
        return 0, 0
    m = jiwer.process_words(ref, normalize(prediction))
    return m.substitutions + m.deletions + m.insertions, len(ref.split())


def compare(base: np.ndarray, final: np.ndarray, groups: list, rounds: int = 4000, seed: int = 0) -> dict:
    """base, final: one (errors, words) row per clip. groups: the speaker (or clip) each row belongs to."""
    _, index = np.unique(groups, return_inverse=True)
    n = index.max() + 1
    totals = {name: np.stack([np.bincount(index, rows[:, k], n) for k in (0, 1)], axis=1)
              for name, rows in (("base", base), ("final", final))}

    def wer(t):
        return 100 * t[..., 0].sum(-1) / t[..., 1].sum(-1)

    picks = np.random.default_rng(seed).integers(0, n, (rounds, n))
    diffs = wer(totals["final"][picks]) - wer(totals["base"][picks])
    low, high = np.percentile(diffs, [2.5, 97.5])
    rate = {name: t[:, 0] / np.maximum(t[:, 1], 1) for name, t in totals.items()}
    return {
        "base": round(wer(totals["base"]), 2),
        "final": round(wer(totals["final"]), 2),
        "difference_points": round(wer(totals["final"]) - wer(totals["base"]), 2),
        "range_95": [round(low, 2), round(high, 2)],
        "groups": int(n),
        "groups_better": int((rate["final"] < rate["base"]).sum()),
        "groups_worse": int((rate["final"] > rate["base"]).sum()),
    }


def speakers(name: str, references: list[str]) -> list[str] | None:
    """Speaker of every clip, in evaluation order, or None when not known."""
    if name == "svarah_test":
        ds, profiles = load_svarah("test", with_profiles=True)
        texts = ds["text"]
    elif name == "common_voice_test":
        from asr.common_voice import cap_per_speaker, data_dir

        file = data_dir() / "test.jsonl"
        if not file.exists():
            return None
        rows = cap_per_speaker([json.loads(line) for line in open(file, encoding="utf-8")], 0)
        texts, profiles = [r["text"] for r in rows], [r["speaker"] for r in rows]
    else:
        return None
    return profiles if list(texts) == references else None  # only when the clips match one to one


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results")
    args = p.parse_args()
    folder = Path(args.results)
    normalize = WhisperTokenizer.from_pretrained("openai/whisper-tiny.en").normalize

    out = {}
    for name in json.loads((folder / "results.json").read_text())["sets"]:
        file = folder / "predictions" / f"{name}.jsonl"
        if not file.exists():
            continue
        rows = [json.loads(line) for line in open(file, encoding="utf-8")]
        counts = {label: np.array([clip_counts(r["reference"], r[label], normalize) for r in rows], dtype=float)
                  for label in ("base", "final")}
        groups = speakers(name, [r["reference"] for r in rows])
        out[name] = {"resampled_by": "speaker" if groups else "clip",
                     **compare(counts["base"], counts["final"], groups or list(range(len(rows))))}
        r = out[name]
        print(f"{name}: {r['base']:.2f}% -> {r['final']:.2f}%, difference {r['difference_points']:+.2f} points, "
              f"95% range {r['range_95'][0]:+.2f} to {r['range_95'][1]:+.2f} (by {r['resampled_by']})")
    (folder / "confidence.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
