"""Batch collation for Whisper sequence-to-sequence training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class WhisperCollator:
    """Turns raw (audio, text) rows into a padded training batch.

    Runs inside the DataLoader worker processes, so log-mel extraction is spread
    over all CPU cores instead of blocking the training loop.

    Labels: the tokenizer prepends <|startoftranscript|>, but the model also
    prepends `decoder_start_token_id` (the same token) when it shifts labels right
    to build decoder inputs. Keeping both would train on a doubled start token
    that never occurs at inference time, so the first label token is dropped.
    """

    processor: Any
    decoder_start_token_id: int
    max_label_length: int = 448  # Whisper's max_target_positions

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        audio = [f["audio"]["array"] for f in features]
        # Leading space: Whisper's pre-training targets start with one (" Hello").
        text = [" " + f["text"].strip() for f in features]

        batch = self.processor.feature_extractor(
            audio, sampling_rate=16_000, return_tensors="pt"
        )  # pads / truncates every clip to the 30 s window

        tokens = self.processor.tokenizer(
            text, padding=True, truncation=True, max_length=self.max_label_length, return_tensors="pt"
        )
        labels = tokens["input_ids"].masked_fill(tokens["attention_mask"].ne(1), -100)
        if (labels[:, 0] == self.decoder_start_token_id).all():
            labels = labels[:, 1:]

        return {"input_features": batch["input_features"], "labels": labels}
