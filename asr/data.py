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
Common Voice    South Asian English from volunteers; see asr/common_voice.py.
NPTEL           swastik17/nptel_109106147: Indian-English lectures from one NPTEL
                course. Its transcripts were produced by Whisper large-v2 (see
                the dataset card), so they are pseudo-labels, not human
                transcripts: training on them distils large-v2 into tiny, and
                WER against them measures agreement with large-v2. Split by
                lecture video, never by clip, so no lecture is in two splits.
Svarah          ai4bharat/Svarah: Indian-accented English from 117 speakers with
                human transcripts. The real accent benchmark here; never trained on.
                Split by speaker profile: a third ("dev") is used to choose
                checkpoints and settings, the rest ("test") only for the final score.
                Gated: accept its terms on the Hub once, then log in.
"""

from __future__ import annotations

import json
import random
import re
import tarfile
import urllib.request
from pathlib import Path

from datasets import Audio, Dataset, load_dataset
from datasets import config as datasets_config

SAMPLING_RATE = 16_000
MAX_AUDIO_SECONDS = 30.0  # Whisper's fixed input window

# Dataset revisions are pinned: the NPTEL split is recomputed by train.py and run_eval.py,
# so the data must not change between training and evaluation.
LIBRISPEECH_REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
NPTEL_REVISION = "9c9bba985b154ea7ab6b11585f0f9eee3a5a7af2"
SVARAH_REVISION = "ebbf7777fe771490696a3f7b007097606fa8c924"

LIBRISPEECH_PARQUET = "hf://datasets/openslr/librispeech_asr@" + LIBRISPEECH_REVISION + "/all/{split}/{files}"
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
    """Folder for small downloaded files (LibriSpeech-PC manifests), next to the datasets cache."""
    path = Path(datasets_config.HF_DATASETS_CACHE) / "asr-finetuning"
    path.mkdir(parents=True, exist_ok=True)
    return path


# LibriSpeech-PC spells out titles ("misses North", "mister Smith", "doctor Grey"), which
# would teach the model unnatural output and, for "misses", a different word than the
# official transcripts (MISSUS) that the test sets use. Restore the usual abbreviations;
# Whisper's normaliser expands them back (Mrs. -> missus, Mr. -> mister, Dr. -> doctor).
_NAME_AHEAD = r"(?=[A-Z][a-z]|O')"  # a capitalised name follows (not "I", "I'm")
_TITLE_SUBS = [
    (re.compile(r"\b[Mm]ister " + _NAME_AHEAD), "Mr. "),
    (re.compile(r"\bMr " + _NAME_AHEAD), "Mr. "),
    (re.compile(r"\b[Mm]issus " + _NAME_AHEAD), "Mrs. "),
    (re.compile(r"\bMrs " + _NAME_AHEAD), "Mrs. "),
    (re.compile(r"\b[Dd]octor " + _NAME_AHEAD), "Dr. "),
    (re.compile(r"\bDr " + _NAME_AHEAD), "Dr. "),
]
_MISSES_TITLE = re.compile(r"\b[Mm]isses " + _NAME_AHEAD)


def restore_titles(pc_text: str, official_text: str) -> str:
    """Abbreviate spelled-out titles in a LibriSpeech-PC transcript.

    "misses" is also a verb ("she misses John"), so it is only treated as the title
    as many times as the official transcript contains MISSUS.
    """
    for pattern, replacement in _TITLE_SUBS:
        pc_text = pattern.sub(replacement, pc_text)
    n_title = len(re.findall(r"\bMISSUS\b", official_text))
    if n_title:
        pc_text = _MISSES_TITLE.sub("Mrs. ", pc_text, count=n_title)
    return pc_text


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


def load_librispeech(split: str, punctuated: bool = True, files: str = "*.parquet") -> Dataset:
    """Load one LibriSpeech split, or only the parquet files matching `files`.

    punctuated=True  -> LibriSpeech-PC text (titles restored, see restore_titles). Kept
                        only where it has exactly the same words as the official
                        transcript once both are normalised; this skips the ~9% of
                        utterances LibriSpeech-PC dropped and the few it re-worded.
    punctuated=False -> the official transcripts (upper case, no punctuation), used
                        for the test sets. WER is computed on normalised text either
                        way. Evaluation skips the few clips over 30 s, so scores are
                        close to, not identical with, published full-set numbers.
    """
    if split not in LIBRISPEECH_SPLITS:
        raise ValueError(f"Unknown LibriSpeech split {split!r}; choose from {list(LIBRISPEECH_SPLITS)}")

    ds = load_dataset("parquet", data_files=LIBRISPEECH_PARQUET.format(split=split, files=files), split="train")
    ds = ds.cast_column("audio", Audio(sampling_rate=SAMPLING_RATE))

    if punctuated:
        from transformers import WhisperTokenizer

        normalize = WhisperTokenizer.from_pretrained("openai/whisper-tiny.en").normalize
        pc = _librispeech_pc_texts(split)
        texts = []
        for utt_id, official in zip(ds["id"], ds["text"]):
            text = pc.get(utt_id)
            if text is not None:
                text = restore_titles(text, official)
                if normalize(text) != normalize(official):
                    text = None
            texts.append(text)
        kept = sum(t is not None for t in texts)
        print(f"LibriSpeech {split}: {kept}/{len(texts)} utterances with verified punctuated text")
        # add_column before filter: filtering only builds an index, nothing is rewritten
        ds = ds.add_column("text_pc", texts)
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
    ds = load_dataset(NPTEL_REPO, split="train", revision=NPTEL_REVISION)
    ds = ds.select_columns(["audio", "text", "source_id"])
    ds = ds.filter(lambda t: bool(t and t.strip()), input_columns=["text"])  # a few clips are empty

    videos = nptel_video_split(ds["source_id"])[split]
    ds = ds.filter(lambda s: s in videos, input_columns=["source_id"])
    ds = ds.cast_column("audio", Audio(sampling_rate=SAMPLING_RATE))
    return ds.select_columns(["audio", "text"])


# --------------------------------------------------------------------------- #
# Svarah (Indian-accented English, unseen speakers)
# --------------------------------------------------------------------------- #
def svarah_dev_profiles(profiles: list[str], dev_frac: float = 1 / 3, seed: int = 42) -> set[str]:
    """Speaker profiles that form the dev part: shuffled, taken until they hold >= dev_frac of the clips."""
    counts: dict[str, int] = {}
    for p in profiles:
        counts[p] = counts.get(p, 0) + 1
    order = sorted(counts)
    random.Random(seed).shuffle(order)
    dev, n = set(), 0
    for p in order:
        if n >= dev_frac * len(profiles):
            break
        dev.add(p)
        n += counts[p]
    return dev


def load_svarah(part: str, with_profiles: bool = False) -> Dataset | tuple[Dataset, list[str]]:
    """part: 'dev' or 'test'. with_profiles also returns the speaker profile of every clip.

    Svarah has no speaker ids. Clips are grouped by all speaker metadata together (age group,
    district, first language, job, ...), so a speaker can never be in both parts.
    """
    ds = load_dataset(SVARAH_REPO, split="test", revision=SVARAH_REVISION)
    audio_col = next(name for name, feat in ds.features.items() if isinstance(feat, Audio))
    text_col = next(c for c in ("text", "transcript", "transcription", "sentence") if c in ds.column_names)
    speaker_cols = [c for c in ds.column_names if c not in (audio_col, text_col, "duration")]
    ds = ds.filter(lambda t: bool(t and t.strip()), input_columns=[text_col])
    profiles = [" | ".join(map(str, values)) for values in zip(*(ds[c] for c in speaker_cols))]
    dev = svarah_dev_profiles(profiles)
    chosen = [i for i, p in enumerate(profiles) if (p in dev) == (part == "dev")]
    ds = ds.select(chosen)
    ds = ds.select_columns([audio_col, text_col])
    if audio_col != "audio":
        ds = ds.rename_column(audio_col, "audio")
    if text_col != "text":
        ds = ds.rename_column(text_col, "text")
    ds = ds.cast_column("audio", Audio(sampling_rate=SAMPLING_RATE))
    return (ds, [profiles[i] for i in chosen]) if with_profiles else ds


# --------------------------------------------------------------------------- #
# Evaluation sets by name
# --------------------------------------------------------------------------- #
def _common_voice_test() -> Dataset:
    from asr.common_voice import load_common_voice  # it imports this module

    return load_common_voice("test")


EVAL_SETS = {
    "svarah_test": lambda: load_svarah("test"),
    "common_voice_test": _common_voice_test,
    "librispeech_test_clean": lambda: load_librispeech("test.clean", punctuated=False),
    "librispeech_test_other": lambda: load_librispeech("test.other", punctuated=False),
    "nptel_test": lambda: load_nptel("test"),
}

EVAL_SET_DESCRIPTIONS = {
    "svarah_test": "Svarah test part (Indian-accented English, human transcripts, speakers never used in training or model selection)",
    "common_voice_test": "Common Voice South Asian English test split (read sentences, unseen speakers)",
    "librispeech_test_clean": "LibriSpeech test-clean (read audiobooks, official test split)",
    "librispeech_test_other": "LibriSpeech test-other (harder read audiobooks, official test split)",
    "nptel_test": "NPTEL held-out lectures: agreement with Whisper-large-v2 pseudo-labels, not human transcripts",
}
