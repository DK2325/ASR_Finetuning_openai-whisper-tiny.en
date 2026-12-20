"""Checks for the parts of the pipeline that silently ruin a fine-tune when wrong.

Run with:  python -m pytest tests
Needs the openai/whisper-tiny.en tokenizer (downloaded once, ~3 MB); no datasets.
"""

import tarfile

import numpy as np
import pytest
import soundfile as sf
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.models.whisper.modeling_whisper import shift_tokens_right

from asr.collator import WhisperCollator
from asr.common_voice import cap_per_speaker, clean_sentence, load_common_voice, prepare
from asr.data import nptel_video_split, restore_titles, svarah_dev_profiles
from asr.metrics import normalized_wer
from confidence import compare
from push_to_hub import beats_base, confidence_text, released_step
from run_eval import results_markdown
from select_pilot import choose, options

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


# --------------------------------------------------------------------------- Common Voice
def test_speaker_cap_is_deterministic_and_complete():
    rows = [{"speaker": "a", "path": i} for i in range(50)] + [{"speaker": "b", "path": i} for i in range(3)]
    kept = cap_per_speaker(rows, 10)
    assert [r["speaker"] for r in kept].count("a") == 10 and [r["speaker"] for r in kept].count("b") == 3
    assert kept == cap_per_speaker(rows, 10)
    assert len(cap_per_speaker(rows, 0)) == 53


@pytest.mark.parametrize("raw, clean", [
    ('  "Hello   there."  ', "Hello there."),
    ("\u201cHello.\u201d", "Hello."),
    ('"Yes," she said, "now."', '"Yes," she said, "now."'),
])
def test_clean_sentence(raw, clean):
    assert clean_sentence(raw) == clean


def make_archive(folder, splits):
    src = folder / "src" / "cv"
    (src / "clips").mkdir(parents=True)
    for split, rows in splits.items():
        lines = ["client_id\tpath\tsentence"]
        for speaker, name, text in rows:
            lines.append(f"{speaker}\t{name}\t{text}")
            tone = 0.1 * np.sin(np.arange(48_000) / 20).astype(np.float32)
            sf.write(src / "clips" / name, tone, 48_000, format="MP3")
        (src / f"{split}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    root = folder / "data"
    root.mkdir()
    with tarfile.open(root / "common_voice.tar.gz", "w:gz") as tar:
        tar.add(src, arcname="cv")
    return root


def test_common_voice_is_unpacked_checked_and_loaded(tmp_path, monkeypatch):
    splits = {s: [(f"{s}-spk", f"{s}{i}.mp3", f'He said "{s}" {i}') for i in range(3)] for s in ("train", "dev", "test")}
    root = make_archive(tmp_path, splits)
    monkeypatch.setenv("COMMON_VOICE_DIR", str(root))
    prepare(expected=None)
    ds = load_common_voice("dev")
    assert sorted(ds["text"]) == [f'He said "dev" {i}' for i in range(3)]
    audio = ds[0]["audio"]
    assert audio["sampling_rate"] == 16_000 and 15_000 < len(audio["array"]) < 18_000
    assert not (root / "common_voice.tar.gz").exists()


def test_common_voice_rejects_shared_speakers(tmp_path, monkeypatch):
    root = make_archive(tmp_path, {s: [("same", f"{s}.mp3", "Hello")] for s in ("train", "dev", "test")})
    monkeypatch.setenv("COMMON_VOICE_DIR", str(root))
    for _ in range(2):  # a second call must not accept what the first one rejected
        with pytest.raises(SystemExit, match="more than one split"):
            prepare(expected=None)


# --------------------------------------------------------------------------- model selection
def test_svarah_dev_profiles_hold_a_third_and_are_stable():
    profiles = [f"p{i}" for i in range(60) for _ in range(i % 9 + 1)]
    dev = svarah_dev_profiles(profiles)
    assert dev == svarah_dev_profiles(list(reversed(profiles)))
    assert 1 / 3 <= sum(p in dev for p in profiles) / len(profiles) < 0.4


def summary(before, best, lr=1e-5, nptel=False):
    return {"validation_wer_before": {"svarah_dev": before}, "validation_wer_best": {"svarah_dev": best},
            "args": {"lr": lr, "with_nptel": nptel}}


def test_pilot_choice():
    runs = {"a": summary(0.17, 0.16), "b": summary(0.17, 0.15, 3e-5, True)}
    assert choose(runs) == "b" and options(runs["b"]["args"]) == "--lr 3e-05 --with_nptel"
    assert choose({"a": summary(0.17, 0.17), "b": summary(0.17, 0.2)}) is None


def test_upload_needs_a_better_svarah_score():
    def results(base, final):
        return {"sets": {"svarah_test": {"wer": {"base": base, "final": final}}}}

    assert beats_base(results(0.17, 0.16))
    assert not beats_base(results(0.17, 0.17)) and not beats_base(None)
    assert not beats_base({"sets": {"svarah_test": {"error": "GatedRepoError"}}})


def test_released_step_is_the_kept_checkpoint():
    assert released_step({"best_checkpoint": "runs/pilot/checkpoint-200", "global_steps": 400}) == 200
    assert released_step({"best_checkpoint": None, "global_steps": 400}) == 400


# --------------------------------------------------------------------------- confidence
def test_confidence_range_separates_real_gains_from_noise():
    rng = np.random.default_rng(1)
    base = np.stack([rng.integers(0, 4, 600), np.full(600, 10)], axis=1).astype(float)
    speakers = [f"s{i // 10}" for i in range(600)]
    better = base.copy()
    better[:, 0] = np.maximum(base[:, 0] - 1, 0)
    real = compare(base, better, speakers)
    assert real["groups"] == 60 and real["range_95"][1] < 0 and real["groups_worse"] == 0
    noise = base.copy()
    noise[:, 0] = rng.permutation(base[:, 0])
    low, high = compare(base, noise, speakers)["range_95"]
    assert low < 0 < high
    assert "not certain" in confidence_text({"svarah_test": compare(base, noise, speakers)})
    assert "larger than chance" in confidence_text({"svarah_test": real}) and confidence_text(None) == ""
