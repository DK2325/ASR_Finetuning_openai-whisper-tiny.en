import os
import json
import torch
import argparse
import librosa
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from evaluate import load
import warnings
warnings.filterwarnings("ignore")

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Whisper base vs fine-tuned model.")
    parser.add_argument("--eval_audio", default="audio_wav/eval/1051-133881-0000.flac", help="Path to single audio file to test")
    parser.add_argument("--batch_test", action="store_true", help="Run a quick batch test instead of single file")
    parser.add_argument("--percentage", type=int, default=15, help="Percentage of val_manifest.json to evaluate (or exact number if under 100). Default is 15 files.")
    return parser.parse_args()

args = parse_args()

# Provide the path where your finetuned model was saved
MODEL_PATH = "./whisper-tiny-finetuned/checkpoint-4181"
BASE_MODEL = "openai/whisper-tiny.en"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device.upper()}")

print("Loading models for comparison...")
processor = WhisperProcessor.from_pretrained(BASE_MODEL)

print("1. Loading Base Whisper Model...")
base_model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL).to(device)
base_model.eval()

print(f"2. Loading Fine-Tuned Whisper Model from {MODEL_PATH}...")
finetuned_model = WhisperForConditionalGeneration.from_pretrained(MODEL_PATH).to(device)
finetuned_model.eval()

def transcribe(audio_path, model, is_base=False):
    y, sr = librosa.load(audio_path, sr=16000)
    input_features = processor(y, sampling_rate=16000, return_tensors="pt").input_features.to(device)
    
    with torch.no_grad():
        predicted_ids = model.generate(input_features)
    
    transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    return transcription.strip()

if not args.batch_test:
    print("\n--- Single File Transcription Test ---")
    print(f"File: {args.eval_audio}\n")
    try:
        base_result = transcribe(args.eval_audio, base_model, is_base=True)
        print(f"Base Whisper:  {base_result}")
        
        tuned_result = transcribe(args.eval_audio, finetuned_model)
        print(f"Tuned Whisper: {tuned_result}")
    except Exception as e:
        print(f"Error accessing file: {e}")

else:
    wer_metric = load("wer")
    print(f"\n--- Batch Evaluation on Val Manifest Subset ({args.percentage}%) ---")
    val_files = []
    val_texts = []
    
    # Read all files first to calculate percentage
    all_val_data = []
    with open("val_manifest_clean.json", "r") as f:
        for line in f:
            all_val_data.append(json.loads(line))
            
    # Calculate how many files to test
    if args.percentage <= 100:
        num_files_to_test = max(1, int(len(all_val_data) * (args.percentage / 100.0)))
    else:
        num_files_to_test = min(args.percentage, len(all_val_data)) # Fallback if user passes exact number
        
    print(f"Testing on {num_files_to_test} files out of {len(all_val_data)}...")
    
    # Take the portion
    test_subset = all_val_data[:num_files_to_test]
    for data in test_subset:
        val_files.append(data["audio_filepath"])
        val_texts.append(data["text"])
            
    base_preds = []
    tuned_preds = []
    
    for i, path in enumerate(val_files):
        print(f"Processing {i+1}/{num_files_to_test}...")
        base_preds.append(transcribe(path, base_model, True))
        tuned_preds.append(transcribe(path, finetuned_model))
        
    base_wer = wer_metric.compute(predictions=base_preds, references=val_texts)
    tuned_wer = wer_metric.compute(predictions=tuned_preds, references=val_texts)
    
    print(f"\n--- Aggregate Metrics ({num_files_to_test} Files) ---")
    print(f"Base WER:  {base_wer:.4f}")
    print(f"Tuned WER: {tuned_wer:.4f}")

