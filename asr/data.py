"""Dataset loading.

Every loader returns a `datasets.Dataset` with exactly two columns:
    audio : Audio(sampling_rate=16_000)
    text  : str  (natural casing and punctuation where the source has it)

Sources
-------
LibriSpeech     openslr/librispeech_asr (parquet), read split-by-split so only the
                requested split is downloaded.
LibriSpeech-PC  OpenSLR SLR145: the same utterances with punctuation and
                capitalisation restored (CC BY 4.0). Used for training targets so
                the model keeps producing readable text instead of the
                upper-case, unpunctuated LibriSpeech transcripts.
NPTEL           swastik17/nptel_109106147: Indian-English lectures from one NPTEL
                course. Split by lecture video, never by clip, so no lecture
                appears in more than one split.
Svarah          ai4bharat/Svarah: Indian-accented English from 117 speakers,
                test-only. Gated: accept its terms on the Hub once, then log in.
"""

from __future__ import annotations

import json
import os
import random
import tarfile
import urllib.request
from pathlib import Path

from datasets import Audio, Dataset, load_dataset

SAMPLING_RATE = 16_000
MAX_AUDIO_SECONDS = 30.0  # Whisper's fixed input window

LIBRISPEECH_PARQUET = "hf://datasets/openslr/librispeech_asr/all/{split}/*.parquet"
LIBRISPEECH_SPLITS = {
    # HF split name      -> LibriSpeech-PC manifest name
    "train.clean.100": "train-clean-100",
    "train.clean.360": "train-clean-360",
    "train.other.500": "train-other-500",
    "validation.clean": "dev-clean",
    "validation.other": "dev-other",
    "test.clean": "test-clean",
    "test.other": "test-other",
}
LIBRISPEECH_PC_URLS = [
    "https://www.openslr.org/resources/145/manifests.tar.gz",
    "https://openslr.trmal.net/resources/145/manifests.tar.gz",
    "https://openslr.elda.org/resources/145/manifests.tar.gz",
]

NPTEL_REPO = "swastik17/nptel_109106147"
SVARAH_REPO = "ai4bharat/Svarah"


def cache_dir() -> Path:
    """Folder for small downloaded files (LibriSpeech-PC manifests)."""
    root = os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface"
    path = Path(root) / "asr-finetuning"
    path.mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------------- #
# LibriSpeech
# --------------------------------------------------------------------------- #
def _librispeech_pc_texts(split: str) -> dict[str, str]:
    """utterance id -> punctuated, cased text from LibriSpeech-PC."""
    manifest_dir = cache_dir() / "librispeech_pc"
    manifest = manifest_dir / f"{LIBRISPEECH_SPLITS[split]}.json"
    if not manifest.exists():
        manifest_dir.mkdir(parents=True, exist_ok=True)
        archive = manifest_dir / "manifests.tar.gz"
        last_error = None
        for url in LIBRISPEECH_PC_URLS:
            try:
                print(f"Downloading LibriSpeech-PC manifests from {url} ...")
                urllib.request.urlretrieve(url, archive)
                break
            except OSError as err:  # try the next mirror
                last_error = err
        else:
            raise RuntimeError(f"Could not download LibriSpeech-PC manifests: {last_error}")
        with tarfile.open(archive) as tar:
            members = [m for m in tar.getmembers() if m.name.endswith(".json") and "/" not in m.name.strip("./")]
            try:
                tar.extractall(manifest_dir, members=members, filter="data")
            except TypeError:  # Python < 3.11.4 has no extraction filters
                tar.extractall(manifest_dir, members=members)
        archive.unlink()

    texts = {}
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            utt_id = Path(row["audio_filepath"]).stem  # e.g. 7026-86943-0000
            texts[utt_id] = row["text"]
    return texts


def load_librispeech(split: str, punctuated: bool = True) -> Dataset:
    """Load one LibriSpeech split.

    punctuated=True  -> LibriSpeech-PC text; utterances it dropped (~9%) are skipped.
    punctuated=False -> the official transcripts (upper case, no punctuation). Use
                        this for test sets so results are comparable with published
                        numbers; WER is computed on normalised text either way.
    """
    if split not in LIBRISPEECH_SPLITS:
        raise ValueError(f"Unknown LibriSpeech split {split!r}; choose from {list(LIBRISPEECH_SPLITS)}")

    ds = load_dataset("parquet", data_files=LIBRISPEECH_PARQUET.format(split=split), split="train")
    ds = ds.cast_column("audio", Audio(sampling_rate=SAMPLING_RATE))

    if punctuated:
        pc = _librispeech_pc_texts(split)
        # add_column before filter: filtering only builds an index, nothing is rewritten
        ds = ds.add_column("text_pc", [pc.get(i) for i in ds["id"]])
        ds = ds.filter(lambda t: t is not None, input_columns=["text_pc"])
        ds = ds.remove_columns("text").rename_column("text_pc", "text")

    return ds.select_columns(["audio", "text"])


# --------------------------------------------------------------------------- #
# NPTEL (Indian English lectures)
# --------------------------------------------------------------------------- #
def nptel_video_split(source_ids: list[str], test_frac: float = 0.10, val_frac: float = 0.05,
                      seed: int = 42) -> dict[str, set[str]]:
    """Assign whole lecture videos to test / validation / train.

    Videos are shuffled with a fixed seed, then taken for the test split until it
    holds >= test_frac of all clips, then for validation until >= val_frac.
    """
    counts: dict[str, int] = {}
    for sid in source_ids:
        counts[sid] = counts.get(sid, 0) + 1
    videos = sorted(counts)
    random.Random(seed).shuffle(videos)

    total = len(source_ids)
    split = {"test": set(), "validation": set(), "train": set()}
    n_test = n_val = 0
    for vid in videos:
        if n_test < test_frac * total:
            split["test"].add(vid)
            n_test += counts[vid]
        elif n_val < val_frac * total:
            split["validation"].add(vid)
            n_val += counts[vid]
        else:
            split["train"].add(vid)
    return split


def load_nptel(split: str) -> Dataset:
    """split: 'train', 'validation' or 'test' (lecture-level, deterministic)."""
    ds = load_dataset(NPTEL_REPO, split="train")
    ds = ds.select_columns(["audio", "text", "source_id"])
    ds = ds.filter(lambda t: bool(t and t.strip()), input_columns=["text"])  # a few clips are empty

    videos = nptel_video_split(ds["source_id"])[split]
    ds = ds.filter(lambda s: s in videos, input_columns=["source_id"])
    ds = ds.cast_column("audio", Audio(sampling_rate=SAMPLING_RATE))
    return ds.select_columns(["audio", "text"])


# --------------------------------------------------------------------------- #
# Svarah (Indian-accented English, unseen speakers)
# --------------------------------------------------------------------------- #
def load_svarah() -> Dataset:
    ds = load_dataset(SVARAH_REPO, split="test")
    audio_col = next(name for name, feat in ds.features.items() if isinstance(feat, Audio))
    text_col = next(c for c in ("text", "transcript", "transcription", "sentence") if c in ds.column_names)
    ds = ds.select_columns([audio_col, text_col])
    if audio_col != "audio":
        ds = ds.rename_column(audio_col, "audio")
    if text_col != "text":
        ds = ds.rename_column(text_col, "text")
    ds = ds.filter(lambda t: bool(t and t.strip()), input_columns=["text"])
    return ds.cast_column("audio", Audio(sampling_rate=SAMPLING_RATE))


# --------------------------------------------------------------------------- #
# Evaluation sets by name
# --------------------------------------------------------------------------- #
EVAL_SETS = {
    "librispeech_test_clean": lambda: load_librispeech("test.clean", punctuated=False),
    "librispeech_test_other": lambda: load_librispeech("test.other", punctuated=False),
    "nptel_test": lambda: load_nptel("test"),
    "svarah": load_svarah,
}

EVAL_SET_DESCRIPTIONS = {
    "librispeech_test_clean": "LibriSpeech test-clean (read audiobooks, official test split)",
    "librispeech_test_other": "LibriSpeech test-other (harder read audiobooks, official test split)",
    "nptel_test": "NPTEL held-out lectures (Indian English; same course as training, unseen videos)",
    "svarah": "Svarah (Indian-accented English, 117 speakers never seen in training)",
}
