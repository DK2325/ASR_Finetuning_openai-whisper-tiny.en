import torch
import argparse
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from datasets import load_dataset, Audio
from evaluate import load
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Indian Accent Model.")
    parser.add_argument("--samples", type=int, default=50, help="Number of validation samples to test (0 = all)")
    return parser.parse_args()

args = parse_args()

# Define model paths
BASE_MODEL = "openai/whisper-tiny.en"
TUNED_MODEL = "./whisper-tiny-indian-accent/checkpoint-186"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device.upper()}")

print("\n1. Loading Base Model...")
processor = WhisperProcessor.from_pretrained(BASE_MODEL)
base_model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL).to(device)
base_model.eval()

print(f"2. Loading Indian-Tuned Model from {TUNED_MODEL}...")
tuned_model = WhisperForConditionalGeneration.from_pretrained(TUNED_MODEL).to(device)
tuned_model.eval()

print("\nLoading Hugging Face Indian English validation split...")
dataset = load_dataset("swastik17/nptel_109106147", split="train", trust_remote_code=True)
columns_to_remove = [col for col in dataset.features.keys() if col not in ["audio", "text"]]
dataset = dataset.remove_columns(columns_to_remove)

# Must split it the exact same way as in the training script to get the true 'validation' set
split_ds = dataset.train_test_split(test_size=0.1, seed=42)
val_dataset = split_ds["test"]

# Ensure 16kHz sampling rate
val_dataset = val_dataset.cast_column("audio", Audio(sampling_rate=16_000))

# Limit samples if requested
if args.samples > 0 and args.samples < len(val_dataset):
    print(f"\nLimiting evaluation to {args.samples} samples for speed...")
    val_dataset = val_dataset.select(range(args.samples))
else:
    print(f"\nEvaluating on ALL {len(val_dataset)} validation samples...")

def transcribe(audio_array, model):
    input_features = processor(audio_array, sampling_rate=16000, return_tensors="pt").input_features.to(device)
    with torch.no_grad():
        predicted_ids = model.generate(input_features, max_length=225)
    transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    return transcription.strip()

print("\nStarting evaluation...")
base_preds = []
tuned_preds = []
references = []

for i in tqdm(range(len(val_dataset)), desc="Transcribing Validation Set"):
    sample = val_dataset[i]
    audio_array = sample["audio"]["array"]
    actual_text = sample["text"]
    references.append(actual_text)
    
    # Run through both models
    base_preds.append(transcribe(audio_array, base_model))
    tuned_preds.append(transcribe(audio_array, tuned_model))

# Calculate Word Error Rate (WER)
wer_metric = load("wer")
base_wer = wer_metric.compute(predictions=base_preds, references=references)
tuned_wer = wer_metric.compute(predictions=tuned_preds, references=references)

print("\n" + "="*50)
print("🇮🇳 INDIAN ACCENT MODEL RESULTS 🇮🇳")
print("="*50)
print(f"Base Whisper WER   : {base_wer:.4f} ({(base_wer * 100):.2f}%)")
print(f"Indian Tuned WER   : {tuned_wer:.4f} ({(tuned_wer * 100):.2f}%)")
print("="*50)
