import os
import torch
import librosa
import argparse
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer
)
from datasets import Dataset, Audio
import json
import numpy as np
from evaluate import load
from collator_whisper import DataCollatorSpeechSeq2SeqWithPadding

# Parse command line arguments
parser = argparse.ArgumentParser(description="Finetune Whisper on Custom Data")
parser.add_argument("--percentage", type=int, default=10, help="Percentage of dataset to use (1-100)")
args = parser.parse_args()

# Use OS optimizations to help out the 4GB RTX 3050 Memory
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Quick Whisper Finetuning Configuration
train_batch_size = 8
num_train_epochs = 1
output_dir = "./whisper-tiny-finetuned"

model_name = "openai/whisper-tiny.en"
print(f"Loading {model_name} processor and model...")

processor = WhisperProcessor.from_pretrained(model_name)
model = WhisperForConditionalGeneration.from_pretrained(model_name)
# Clear unecessary forced decoding so model predicts naturally
model.config.forced_decoder_ids = None
model.config.suppress_tokens = []

# Freeze encoder layers to save VRAM and greatly speed up the process!
model.freeze_encoder()

def load_manifest(manifest_path):
    data = []
    with open(manifest_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    return Dataset.from_dict({
        "audio": [x["audio_filepath"] for x in data],
        "text": [x["text"] for x in data]  # Unlike Wav2Vec2, Whisper loves mixed-case/punctuation! 
    })

print("Loading existing manifests into Hugging Face Datasets...")
# Use the pre-cleaned manifests so we don't have to check for corruption!
train_dataset = load_manifest("train_manifest_clean.json")
val_dataset = load_manifest("val_manifest_clean.json")

print(f"Sub-sampling to {args.percentage}% of the dataset...")
if args.percentage < 100:
    train_subset_size = int(len(train_dataset) * (args.percentage / 100.0))
    val_subset_size = int(len(val_dataset) * (args.percentage / 100.0))
    train_dataset = train_dataset.shuffle(seed=42).select(range(train_subset_size))
    val_dataset = val_dataset.shuffle(seed=42).select(range(val_subset_size))

train_dataset = train_dataset.cast_column("audio", Audio(sampling_rate=16_000))
val_dataset = val_dataset.cast_column("audio", Audio(sampling_rate=16_000))

# Initialize Data Collator
data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

wer_metric = load("wer")

def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids

    # Replace -100 with the pad_token_id
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

    # Decode Predictions
    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    # Decode Labels
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}


training_args = Seq2SeqTrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=train_batch_size,
    gradient_accumulation_steps=4, # Still grouping for higher quality gradients!
    learning_rate=1e-5,
    warmup_steps=100,
    num_train_epochs=num_train_epochs,
    eval_strategy="no", # Disabled eval to speed up training massively!
    fp16=torch.cuda.is_available(),
    tf32=torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8,
    save_steps=200,
    logging_steps=50,
    predict_with_generate=False, # We will do this manually in inference later
    generation_max_length=225,
    save_total_limit=2,
    dataloader_num_workers=0, # Protect Windows RAM Limit!
    remove_unused_columns=False, # Essential for sliding window Audio passing!
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=data_collator,
    processing_class=processor.feature_extractor,
)

print("Starting Fast Whisper-Tiny Training Pipeline...")
trainer.train()