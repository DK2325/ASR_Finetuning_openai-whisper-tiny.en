"""Live microphone demo: the original and the fine-tuned model, side by side.

    python mic_demo.py                                # fine-tuned model from runs/indian_blend/final
    python mic_demo.py --model <user>/<repo>          # or any Hub id / local folder
"""

from __future__ import annotations

import argparse
import warnings

import librosa
import numpy as np
import sounddevice as sd
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers import logging as hf_logging

warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()

BASE_MODEL = "openai/whisper-tiny.en"
SAMPLE_RATE = 16_000


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="runs/indian_blend/final", help="Fine-tuned model (Hub id or local folder)")
    p.add_argument("--seconds", type=float, default=5.0, help="Recording length per take")
    p.add_argument("--device_id", type=int, help="Input device index (default: system default)")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = WhisperProcessor.from_pretrained(BASE_MODEL)
    models = {
        "Original whisper-tiny.en": WhisperForConditionalGeneration.from_pretrained(BASE_MODEL),
        "Fine-tuned": WhisperForConditionalGeneration.from_pretrained(args.model),
    }
    for m in models.values():
        m.to(device).eval()

    if args.device_id is None:
        print("Input devices:")
        for i, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] > 0:
                print(f"  [{i}] {dev['name']}")
        choice = input("Device number (Enter for default): ").strip()
        args.device_id = int(choice) if choice.isdigit() else None
    mic = sd.query_devices(args.device_id, "input")
    native_rate = int(mic["default_samplerate"])
    print(f"Using: {mic['name']} ({native_rate} Hz)")

    while True:
        try:
            input(f"\nPress Enter and speak for {args.seconds:g} s (Ctrl+C to quit)...")
        except (KeyboardInterrupt, EOFError):
            print()
            return
        rec = sd.rec(int(args.seconds * native_rate), samplerate=native_rate, channels=1,
                     dtype="float32", device=args.device_id)
        sd.wait()
        audio = np.squeeze(rec)
        if native_rate != SAMPLE_RATE:  # record at the mic's own rate, resample for Whisper
            audio = librosa.resample(audio, orig_sr=native_rate, target_sr=SAMPLE_RATE)
        if np.abs(audio).max() < 0.01:
            print("Very quiet recording: is the right microphone selected and unmuted?")

        feats = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features.to(device)
        for name, model in models.items():
            with torch.inference_mode():
                ids = model.generate(feats, max_new_tokens=220)
            print(f"{name:>26}: {processor.batch_decode(ids, skip_special_tokens=True)[0].strip()}")


if __name__ == "__main__":
    main()
