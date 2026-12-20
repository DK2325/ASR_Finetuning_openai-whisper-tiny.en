"""Average the weights of the original and the fine-tuned model, and keep the best mix.

weights = (1 - share) * original + share * fine-tuned. A mix often keeps more of the original
model's general ability than the fine-tuned model alone. The finished pilot runs compete too:
a short run can generalise better than the full one. Everything is chosen on the Svarah dev
speakers; nothing here touches a test set.

    python blend.py --tuned runs/indian/final --out runs/indian_blend
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from asr.data import load_librispeech, load_svarah
from asr.metrics import normalized_wer
from run_eval import EvalCollator, default_workers


def mix(original: dict, tuned: dict, share: float) -> dict:
    return {k: (1 - share) * original[k] + share * tuned[k] for k in original}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="openai/whisper-tiny.en")
    p.add_argument("--tuned", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--also", default="runs/pilot_*/final", help="Pattern for other fine-tuned models to try.")
    p.add_argument("--shares", nargs="+", type=float, default=[0.25, 0.5, 0.75, 1.0])
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_samples", type=int, default=0, help="Clips per set (0 = all), for quick tests.")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = WhisperProcessor.from_pretrained(args.base)
    model = WhisperForConditionalGeneration.from_pretrained(args.base)
    original = {k: v.clone() for k, v in model.state_dict().items()}
    sources = [args.tuned] + sorted(p.as_posix() for p in Path().glob(args.also) if p.as_posix() != args.tuned)
    tuned = {s: WhisperForConditionalGeneration.from_pretrained(s).state_dict() for s in sources}

    general = load_librispeech("validation.other", punctuated=False)
    sets = {"svarah_dev": load_svarah("dev"),
            "librispeech": general.shuffle(seed=42).select(range(min(500, len(general))))}

    results = {}
    for source, share in [(args.tuned, 0.0)] + [(src, s) for src in sources for s in args.shares if s]:
        model.float().load_state_dict({k: v.to(model.device) for k, v in mix(original, tuned[source], share).items()})
        model.to(device, dtype).eval()
        scores = {}
        for name, ds in sets.items():
            if args.max_samples:
                ds = ds.select(range(min(args.max_samples, len(ds))))
            refs, hyps = [], []
            for feats, texts, _, _ in DataLoader(ds, batch_size=args.batch_size, num_workers=default_workers(),
                                                 collate_fn=EvalCollator(processor)):
                if feats is None:
                    continue
                with torch.inference_mode():
                    ids = model.generate(feats.to(device, dtype), max_new_tokens=220)
                refs += texts
                hyps += processor.batch_decode(ids, skip_special_tokens=True)
            scores[name] = round(normalized_wer(hyps, refs, processor.tokenizer), 4)
        results[source if share else "original model", share] = scores
        print(f"{source if share else 'original model'}, share {share:.2f}: "
              + ", ".join(f"{n} {100 * w:.2f}%" for n, w in scores.items()), flush=True)

    source, best = min((k for k in results if k[1]), key=lambda k: results[k]["svarah_dev"])
    out = Path(args.out)
    model.cpu().float().load_state_dict(mix(original, tuned[source], best))
    model.save_pretrained(out / "final")
    processor.save_pretrained(out / "final")
    summary = {"tuned": source, "share_of_tuned": best,
               "dev_wer": [{"model": m, "share": s, **r} for (m, s), r in results.items()]}
    (out / "blend_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Best: {source} with share {best:.2f}. Saved to {out / 'final'}")


if __name__ == "__main__":
    main()
