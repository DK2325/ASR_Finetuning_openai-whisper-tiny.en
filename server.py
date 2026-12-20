"""VoiceScribe: FastAPI server for the fine-tuned Whisper model and its web page.

    python server.py                                  # model from runs/indian_blend/final
    python server.py --model <user>/<repo>            # or any Hub id / local folder
    then open http://127.0.0.1:8000

Model choice, in order: --model, the VOICESCRIBE_MODEL environment variable,
runs/indian_blend/final if it exists, otherwise the original openai/whisper-tiny.en.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import time
import warnings
from pathlib import Path

import librosa
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from transformers import logging as hf_logging
from transformers import pipeline

warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()

ROOT = Path(__file__).parent
BASE_MODEL = "openai/whisper-tiny.en"
LOCAL_FINAL = ROOT / "runs" / "indian_blend" / "final"
SAMPLE_RATE = 16_000
MAX_UPLOAD_MB = 50


def resolve_model(cli_value: str | None) -> str:
    if cli_value:
        return cli_value
    if os.environ.get("VOICESCRIBE_MODEL"):
        return os.environ["VOICESCRIBE_MODEL"]
    if LOCAL_FINAL.exists():
        return str(LOCAL_FINAL)
    print(f"WARNING: no fine-tuned model found at {LOCAL_FINAL}; serving the original {BASE_MODEL}.")
    return BASE_MODEL


parser = argparse.ArgumentParser(description="VoiceScribe ASR server")
parser.add_argument("--model", help="Hub id or local folder of the model to serve")
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=8000)
args, _ = parser.parse_known_args()

MODEL = resolve_model(args.model)
device = 0 if torch.cuda.is_available() else -1
print(f"Loading {MODEL} on {'GPU' if device == 0 else 'CPU'} ...")
asr = pipeline(
    "automatic-speech-recognition",
    model=MODEL,
    device=device,
    dtype=torch.float16 if device == 0 else torch.float32,
)
print("Model ready.")

# Whisper tags non-speech with things like [MUSIC], (wind blowing) or ♪; keep only words.
_TAG_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)|[♪♫]")


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", _TAG_RE.sub(" ", text)).strip()


app = FastAPI(title="VoiceScribe ASR")


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL, "device": "cuda" if device == 0 else "cpu"}


@app.get("/info")
def info():
    """Model name plus evaluation results (if run_eval.py has been run) for the web page."""
    results_file = ROOT / "results" / "results.json"
    results = json.loads(results_file.read_text()) if results_file.exists() else None
    return {"model": MODEL, "fine_tuned": MODEL != BASE_MODEL, "results": results}


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Empty audio upload")
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File larger than {MAX_UPLOAD_MB} MB")

    try:
        # soundfile backend: WAV, FLAC, OGG and MP3, resampled to 16 kHz mono
        audio, _ = librosa.load(io.BytesIO(raw), sr=SAMPLE_RATE, mono=True)
    except Exception:
        raise HTTPException(400, "Could not decode audio. Supported formats: WAV, FLAC, OGG, MP3.")
    if audio.size == 0:
        raise HTTPException(400, "Decoded audio is empty")

    start = time.perf_counter()
    # chunk_length_s splits long recordings into overlapping 30 s windows and
    # stitches the text back together, so word boundaries are not cut.
    out = asr({"raw": audio, "sampling_rate": SAMPLE_RATE}, chunk_length_s=30, batch_size=8)
    elapsed = time.perf_counter() - start
    text = clean_text(out["text"])

    seconds = len(audio) / SAMPLE_RATE
    print(f"[transcribe] {file.filename} audio={seconds:.1f}s infer={elapsed:.2f}s -> {text!r}", flush=True)
    return {"text": text, "seconds_audio": round(seconds, 2), "seconds_infer": round(elapsed, 2)}


# The web page; mounted last so the API routes above take priority.
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")


if __name__ == "__main__":
    import uvicorn

    print(f"Open http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)
