"""Common Voice South Asian English: download, check and load.

Source: "Common Voice Scripted Speech 26.0 - South Asian English (India, Pakistan, Sri Lanka)"
https://mozilladatacollective.com/datasets/cmrt70sar001umm07jwxzhw89
CC0-1.0, volunteer-checked clips only, 166 h from 2,453 speakers, already split so that no
speaker is in two splits. Its terms forbid identifying speakers and re-hosting the data.

Downloading needs a free Mozilla Data Collective account that has accepted the dataset's terms,
and an API key in MDC_API_KEY. The key is only read from the environment, never stored.

    python -m asr.common_voice        # download, unpack and check (skipped when already done)
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import tarfile
import time
from multiprocessing.pool import ThreadPool
from pathlib import Path

import requests
import soundfile as sf
from datasets import Audio, Dataset

from asr.data import MAX_AUDIO_SECONDS, SAMPLING_RATE, cache_dir

DATASET_ID = "cmrt70sar001umm07jwxzhw89"
DATASET_PAGE = f"https://mozilladatacollective.com/datasets/{DATASET_ID}"
DOWNLOAD_API = f"https://mozilladatacollective.com/api/datasets/{DATASET_ID}/download"
SHA256 = "6ce696b5bc429213e45cba1a4e034b015540d8d51b85389b7a753217de0c9b44"
CLIPS = {"train": 101_702, "dev": 6_533, "test": 3_864}  # from the dataset page
MIN_AUDIO_SECONDS = 0.5


def data_dir() -> Path:
    return Path(os.environ.get("COMMON_VOICE_DIR") or cache_dir() / "common_voice_south_asian")


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def _download_url() -> dict:
    key = os.environ.get("MDC_API_KEY", "").strip()
    if not key:
        raise SystemExit("MDC_API_KEY is not set. Create a key at https://mozilladatacollective.com/profile/credentials")
    r = requests.post(DOWNLOAD_API, headers={"Authorization": f"Bearer {key}"}, timeout=60)
    if r.status_code == 401:
        raise SystemExit("Mozilla Data Collective rejected the API key. Copy it again from your credentials page.")
    if r.status_code == 403:
        raise SystemExit(f"Access denied: complete your profile and accept the terms at {DATASET_PAGE} , then retry.")
    if r.status_code == 429:
        raise SystemExit("Mozilla Data Collective download limit reached; it resets at midnight UTC.")
    r.raise_for_status()
    return r.json()


def _download(archive: Path, attempts: int = 8) -> None:
    part = archive.with_suffix(".part")
    for attempt in range(1, attempts + 1):
        info = _download_url()
        total = int(info["sizeBytes"])
        have = part.stat().st_size if part.exists() else 0
        if have > total:
            part.unlink()
            have = 0
        if have < total:
            try:
                headers = {"Range": f"bytes={have}-"} if have else {}
                with requests.get(info["downloadUrl"], headers=headers, stream=True, timeout=60) as r:
                    r.raise_for_status()
                    mode = "ab" if r.status_code == 206 else "wb"  # 200: server ignored the range
                    with open(part, mode) as f:
                        for chunk in r.iter_content(1 << 22):
                            f.write(chunk)
            except requests.RequestException as err:
                print(f"Download interrupted ({type(err).__name__}), attempt {attempt}/{attempts}")
                time.sleep(5)
        if part.exists() and part.stat().st_size == total:
            part.rename(archive)
            return
    raise SystemExit("Could not complete the Common Voice download; run the same command again to resume.")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# Unpack and check
# --------------------------------------------------------------------------- #
def clean_sentence(text: str) -> str:
    """Collapse whitespace and drop quotation marks that wrap the whole sentence."""
    text = " ".join((text or "").split())
    for left, right in (('"', '"'), ("\u201c", "\u201d")):
        inner = text[1:-1]
        if len(text) > 2 and text[0] == left and text[-1] == right and left not in inner and right not in inner:
            text = inner.strip()
    return text


def _clip_seconds(path: str) -> float:
    """Decode the whole clip, so that a damaged file is found now and not during training."""
    try:
        audio, rate = sf.read(path, dtype="float32")
        return len(audio) / rate
    except Exception:
        return 0.0


def _read_split(root: Path, split: str, clips: dict[str, str]) -> list[dict]:
    files = [p for p in root.rglob("*.tsv") if p.stem == split]
    if len(files) != 1:
        raise SystemExit(f"Expected one {split}.tsv in the archive, found {len(files)}. "
                         f"TSV files: {sorted(p.name for p in root.rglob('*.tsv'))}")
    rows = []
    with open(files[0], encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            name = Path(row["path"]).name
            rows.append({"path": clips.get(name) or clips.get(name + ".mp3"),
                         "text": clean_sentence(row["sentence"]), "speaker": row["client_id"]})
    return rows


def prepare(expected: dict[str, int] | None = CLIPS) -> Path:
    """Download, unpack and check the data once; later calls return immediately."""
    root = data_dir()
    if all((root / f"{split}.jsonl").exists() for split in CLIPS):
        return root
    root.mkdir(parents=True, exist_ok=True)
    unpacked, done = root / "unpacked", root / "unpacked.ok"
    if not done.exists():
        archive = root / "common_voice.tar.gz"
        if not archive.exists():
            print("Downloading Common Voice South Asian English (3.83 GB) ...", flush=True)
            _download(archive)
        if expected is not None and _sha256(archive) != SHA256:
            print("WARNING: the archive differs from the version this project was written for.")
        print("Unpacking ...", flush=True)
        with tarfile.open(archive) as tar:
            tar.extractall(unpacked, filter="data")
        done.touch()
        archive.unlink()

    clips = {p.name: str(p) for p in unpacked.rglob("*.mp3")}
    speakers: dict[str, set[str]] = {}
    for split in CLIPS:
        rows = _read_split(unpacked, split, clips)
        if expected is not None and len(rows) != expected[split]:
            print(f"WARNING: {split} has {len(rows):,} clips, the dataset page says {expected[split]:,}.")
        speakers[split] = {r["speaker"] for r in rows}
        usable = [r for r in rows if r["path"] and any(c.isalpha() for c in r["text"])]
        with ThreadPool(max(1, os.cpu_count() or 1)) as pool:
            seconds = pool.map(_clip_seconds, [r["path"] for r in usable], chunksize=64)
        kept = [{**r, "seconds": round(s, 2)} for r, s in zip(usable, seconds)
                if MIN_AUDIO_SECONDS <= s <= MAX_AUDIO_SECONDS]
        if len(kept) < 0.95 * len(rows):
            raise SystemExit(f"Common Voice {split}: only {len(kept)} of {len(rows)} clips are usable, something is wrong.")
        with open(root / f"{split}.tmp", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
        print(f"Common Voice {split}: {len(kept):,}/{len(rows):,} clips usable, "
              f"{sum(r['seconds'] for r in kept) / 3600:.1f} h, {len(speakers[split]):,} speakers", flush=True)
    if speakers["train"] & (speakers["dev"] | speakers["test"]) or speakers["dev"] & speakers["test"]:
        raise SystemExit("Common Voice: a speaker appears in more than one split.")
    for split in CLIPS:  # only now is the data accepted
        (root / f"{split}.tmp").replace(root / f"{split}.jsonl")
    return root


# --------------------------------------------------------------------------- #
# Load
# --------------------------------------------------------------------------- #
def cap_per_speaker(rows: list[dict], limit: int, seed: int = 42) -> list[dict]:
    """Keep at most `limit` random clips per speaker (0 = all), so a few voices don't dominate."""
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    if not limit:
        return rows
    count: dict[str, int] = {}
    kept = []
    for r in rows:
        count[r["speaker"]] = count.get(r["speaker"], 0) + 1
        if count[r["speaker"]] <= limit:
            kept.append(r)
    return kept


def load_common_voice(split: str, max_per_speaker: int = 0) -> Dataset:
    """split: 'train', 'dev' or 'test'."""
    with open(prepare() / f"{split}.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    kept = cap_per_speaker(rows, max_per_speaker)
    print(f"Common Voice {split}: using {len(kept):,} of {len(rows):,} clips, "
          f"{sum(r['seconds'] for r in kept) / 3600:.1f} h, {len({r['speaker'] for r in kept}):,} speakers")
    ds = Dataset.from_dict({"audio": [r["path"] for r in kept], "text": [r["text"] for r in kept]})
    return ds.cast_column("audio", Audio(sampling_rate=SAMPLING_RATE))


if __name__ == "__main__":
    print(f"Common Voice ready in {prepare()}")
