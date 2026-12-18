"""Checks for the parts of the pipeline that silently ruin a fine-tune when wrong.

Run with:  python -m pytest tests
Needs the openai/whisper-tiny.en tokenizer (downloaded once, ~3 MB); no datasets.
"""

import numpy as np
import pytest
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.models.whisper.modeling_whisper import shift_tokens_right

from asr.collator import WhisperCollator
from asr.data import nptel_video_split, restore_titles
from asr.metrics import normalized_wer
from run_eval import results_markdown

SOT, NO_TIMESTAMPS, EOT = 50257, 50362, 50256


@pytest.fixture(scope="module")
def processor():
    return WhisperProcessor.from_pretrained("openai/whisper-tiny.en")


@pytest.fixture(scope="module")
def config():
    return WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny.en").config


def make_batch(processor, config, texts):
    collator = WhisperCollator(processor, config.decoder_start_token_id)
    rows = [{"audio": {"array": np.zeros(16_000 * (i + 1), dtype=np.float32)}, "text": t} for i, t in enumerate(texts)]
    return collator(rows)


# --------------------------------------------------------------------------- collator
def test_decoder_sees_exactly_one_start_token(processor, config):
    batch = make_batch(processor, config, ["Hello, world.", "Hi"])
    decoder_input = shift_tokens_right(batch["labels"], config.pad_token_id, config.decoder_start_token_id)
    assert decoder_input[:, 0].tolist() == [SOT, SOT]
    assert decoder_input[:, 1].tolist() == [NO_TIMESTAMPS, NO_TIMESTAMPS]
    assert (batch["labels"] != SOT).all()


def test_labels_end_with_eot_and_padding_is_ignored(processor, config):
    labels = make_batch(processor, config, ["A much longer sentence here.", "Hi"])["labels"]
    long_row, short_row = labels.tolist()
    assert long_row[-1] == EOT and -100 not in long_row
    first_pad = short_row.index(-100)
    assert short_row[first_pad - 1] == EOT and set(short_row[first_pad:]) == {-100}


def test_features_are_padded_to_whisper_window(processor, config):
    batch = make_batch(processor, config, ["a", "b"])
    assert tuple(batch["input_features"].shape) == (2, 80, 3000)


def test_labels_decode_back_to_text(processor, config):
    labels = make_batch(processor, config, ["Dr. Rao's lecture, part 2."])["labels"][0]
    assert processor.tokenizer.decode(labels, skip_special_tokens=True).strip() == "Dr. Rao's lecture, part 2."


# --------------------------------------------------------------------------- data
def test_nptel_split_is_by_video_and_deterministic():
    ids = [f"vid{v}" for v in range(40) for _ in range(v % 7 + 5)]  # uneven clips per video
    split = nptel_video_split(ids)
    assert split == nptel_video_split(ids)
    assert not (split["train"] & split["test"] or split["train"] & split["validation"] or split["test"] & split["validation"])
    assert split["train"] | split["test"] | split["validation"] == set(ids)
    clips = {name: sum(1 for i in ids if i in vids) for name, vids in split.items()}
    assert clips["test"] >= 0.10 * len(ids) and clips["validation"] >= 0.05 * len(ids)


@pytest.mark.parametrize("pc, official, expected", [
    ("It was misses North's voice.", "IT WAS MISSUS NORTH'S VOICE", "It was Mrs. North's voice."),
    ("She misses John every day.", "SHE MISSES JOHN EVERY DAY", "She misses John every day."),
    ("Then mister Smith left.", "THEN MISTER SMITH LEFT", "Then Mr. Smith left."),
    ("doctor Grey said so.", "DOCTOR GREY SAID SO", "Dr. Grey said so."),
    ("The doctor I met was kind.", "THE DOCTOR I MET WAS KIND", "The doctor I met was kind."),
])
def test_restore_titles(pc, official, expected):
    assert restore_titles(pc, official) == expected


# --------------------------------------------------------------------------- metric
def test_wer_ignores_formatting(processor):
    tok = processor.tokenizer
    assert normalized_wer(["Hello, World! It's Mrs. Rao."], ["HELLO WORLD IT IS MISSUS RAO"], tok) == 0.0
    assert normalized_wer(["twenty percent"], ["20%"], tok) == 0.0


def test_wer_counts_real_errors_and_skips_empty_references(processor):
    tok = processor.tokenizer
    assert normalized_wer(["the cat sat", "anything"], ["the hat sat", "um"], tok) == pytest.approx(1 / 3)


def test_results_table_marks_skipped_sets():
    results = {
        "models": {"base": "a", "final": "b"},
        "sets": {
            "x": {"description": "Set X", "clips": 10, "wer": {"base": 0.2, "final": 0.1}},
            "y": {"description": "Set Y", "error": "GatedRepoError"},
        },
    }
    table = results_markdown(results)
    assert "| Set X | 10 | 20.00% | 10.00% |" in table
    assert "| Set Y | - | skipped | skipped |" in table
    assert "Set X: -50.0%" in table
