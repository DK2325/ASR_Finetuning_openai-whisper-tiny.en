"""Compare the short pilot runs and print the training options of the best one.

Exit code 3 when no pilot beats the original model on the Svarah dev speakers: a full run is
then not worth paying for.

    python select_pilot.py runs/pilot_*
"""

import json
import sys
from pathlib import Path

OPTIONS = ("lr", "with_nptel")  # what the pilots vary
METRIC = "svarah_dev"


def choose(summaries: dict[str, dict]) -> str | None:
    best = min(summaries, key=lambda n: summaries[n]["validation_wer_best"][METRIC])
    s = summaries[best]
    return best if s["validation_wer_best"][METRIC] < s["validation_wer_before"][METRIC] else None


def options(args: dict) -> str:
    return f"--lr {args['lr']}" + (" --with_nptel" if args["with_nptel"] else "")


def main() -> None:
    summaries = {}
    for folder in sys.argv[1:]:
        f = Path(folder) / "train_summary.json"
        if f.exists():
            summaries[folder] = json.loads(f.read_text())
    if not summaries:
        sys.exit("No finished pilot runs found.")
    print("Pilot runs (WER before -> after):", file=sys.stderr)
    for name, s in summaries.items():
        wers = ", ".join(f"{k} {100 * s['validation_wer_before'][k]:.2f}% -> {100 * v:.2f}%"
                         for k, v in s["validation_wer_best"].items())
        print(f"  {name} ({options(s['args'])}): {wers}", file=sys.stderr)
    best = choose(summaries)
    if best is None:
        print("No pilot beat the original model on Indian accents.", file=sys.stderr)
        sys.exit(3)
    print(f"Best: {best}", file=sys.stderr)
    print(options(summaries[best]["args"]))


if __name__ == "__main__":
    main()
