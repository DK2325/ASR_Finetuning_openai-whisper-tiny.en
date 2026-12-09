"""Word error rate on normalised text.

Raw WER punishes differences in casing and punctuation ("Hello, world." vs
"hello world" counts as two errors). That measures formatting, not recognition,
and makes models with different output styles impossible to compare. Both
predictions and references therefore go through Whisper's English text
normaliser (lower case, punctuation removed, numbers and spellings
standardised, fillers like "um" dropped) before scoring, as in the Whisper paper.
"""

from __future__ import annotations

import jiwer


def normalized_wer(predictions: list[str], references: list[str], tokenizer) -> float:
    """WER after Whisper English normalisation.

    Pairs whose reference is empty after normalisation are skipped, because WER is
    undefined for them.
    """
    preds, refs = [], []
    for pred, ref in zip(predictions, references):
        ref_norm = tokenizer.normalize(ref)
        if ref_norm.strip():
            refs.append(ref_norm)
            preds.append(tokenizer.normalize(pred))
    if not refs:
        raise ValueError("No non-empty references to score.")
    return jiwer.wer(refs, preds)
