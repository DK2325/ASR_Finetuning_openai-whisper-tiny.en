import os
import torch
import argparse
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer
)
from datasets import load_dataset, Audio
from collator_whisper import DataCollatorSpeechSeq2SeqWithPadding

# Optimize memory for RTX 3050 4GB!
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

parser = argparse.ArgumentParser(description="Continual Learning on Indian English Dataset")
parser.add_argument("--percentage", type=int, default=100, help="Percentage of Indian dataset to use")
args = parser.parse_args()

print("Loading Indian English Dataset from Hugging Face Cache...")
dataset = load_dataset("swastik17/nptel_109106147", split="train", trust_remote_code=True)

# We only need 'audio' and 'text'. Drop everything else to prevent mapping crashes.
columns_to_remove = [col for col in dataset.features.keys() if col not in ["audio", "text"]]
dataset = dataset.remove_columns(columns_to_remove)

# Handle dataset splits correctly
train_dataset = dataset
print("No validation split found. Auto-splitting 10% for validation...")
split_ds = train_dataset.train_test_split(test_size=0.1, seed=42)
train_dataset = split_ds["train"]
val_dataset = split_ds["test"]

if args.percentage < 100:
    train_subset_size = int(len(train_dataset) * (args.percentage / 100.0))
    val_subset_size = int(len(val_dataset) * (args.percentage / 100.0))
    train_dataset = train_dataset.shuffle(seed=42).select(range(train_subset_size))
    val_dataset = val_dataset.shuffle(seed=42).select(range(val_subset_size))

# Ensure 16kHz sampling rate
train_dataset = train_dataset.cast_column("audio", Audio(sampling_rate=16_000))

# THIS IS THE SECRET SAUCE: Load YOUR already fine-tuned model!
PREVIOUS_MODEL_PATH = "./whisper-tiny-finetuned/checkpoint-4181"
print(f"\nLoading your already-tuned model from {PREVIOUS_MODEL_PATH}...")

# Still use OpenAI's processor to format texts/audio correctly
processor = WhisperProcessor.from_pretrained("openai/whisper-tiny.en")
model = WhisperForConditionalGeneration.from_pretrained(PREVIOUS_MODEL_PATH)

# Clear forced decoding and freeze encoder to protect our 4GB VRAM
model.config.forced_decoder_ids = None
model.config.suppress_tokens = []
model.freeze_encoder()

data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

training_args = Seq2SeqTrainingArguments(
    output_dir="./whisper-tiny-indian-accent", # NEW OUTPUT FOLDER
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,
    learning_rate=1e-5,
    warmup_steps=50,
    num_train_epochs=1,
    eval_strategy="no", # Disabled to speed up the process immensely
    fp16=torch.cuda.is_available(),
    tf32=torch.cuda.is_available(),
    save_steps=200,
    logging_steps=50,
    predict_with_generate=False,
    dataloader_num_workers=0, # Protect Windows RAM Limit!
    remove_unused_columns=False, # Required for Whisper mapping
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=data_collator,
    processing_class=processor.feature_extractor,
)

print("\nStarting Continual Learning (Indian English Accent Adaptation)...")
trainer.train()
print("\nDone! Your new Accent Model is saved to ./whisper-tiny-indian-accent")