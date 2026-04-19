# Extreme ASR Fine-Tuning: From Wav2Vec2 to Whisper (Hardware Constrained) 🚀

## Overview
This project is an end-to-end Machine Learning pipeline demonstrating how to fine-tune state-of-the-art Automatic Speech Recognition (ASR) models under strict hardware constraints (4GB VRAM). 

Initially starting as a standard PyTorch/Wav2Vec2 fine-tuning task, the pipeline was completely re-architected to use **OpenAI's Whisper (Seq2Seq)** to bypass crippling Out-Of-Memory (OOM) errors and drastically reduce training time from 300+ hours down to under 2 hours.

Furthermore, this project employs **Continual Learning** to achieve **Accent Robustness**, successfully adapting the baseline model to strictly recognize Indian-English phonetics.

---

## 🏆 Key Achievements & Metrics
- **73.7% Relative WER Reduction:** Fine-tuned OpenAI’s `whisper-tiny.en` on custom unpunctuated datasets, dropping the baseline Word Error Rate (WER) from **28.13% to 7.38%** across 15,000 validation files.
- **Accent Robustness (Indian English):** Utilized Continual Learning on the NPTEL Indian English corpus to adapt the acoustic model to regional accents, yielding an additional **18.7% relative WER reduction** on unseen Indian speakers.
- **Hardware Optimization:** Overcame strict 4GB VRAM limits on Windows 11 by freezing transformer encoder layers, applying gradient accumulation, utilizing FP16 mixed precision, and engineering single-threaded lazy data loading.
- **Real-Time Inference:** Built a live microphone streaming script matching zero-latency inferences against base and tuned models side-by-side to prove domain adaptation.

---

## 🛠️ Technology Stack
* **Frameworks:** PyTorch, Hugging Face `transformers`, `datasets`, `evaluate`
* **Models:** OpenAI `whisper-tiny.en`
* **Audio Processing:** `librosa`, `soundfile`, `sounddevice` (Live Mic)
* **Hardware:** Windows 11, Ryzen 5 5600H, NVIDIA RTX 3050 (4GB VRAM)

---

## 📂 Project Structure

```
ASR-Finetuning-Windows/
├── clean_manifests.py          # Validates & removes corrupted audio files from train data
├── collator_whisper.py         # Custom DataCollator to extract Mel-Spectrograms dynamically
├── train_hf_whisper.py         # Pipeline to fine-tune Base Whisper on clean LibriSpeech
├── inference_test.py           # Evaluates WER of Base vs Tuned model on 15k-file validation set
├── train_indian_accent.py      # Continual Learning script for Indian English adaptation
├── evaluate_indian_accent.py   # Extracts 10% Indian validation split & evaluates WER
├── test_microphone.py          # Real-time microphone audio transcription tester
├── train_manifest_clean.json   # Processed JSON training manifest (Generated)
└── val_manifest_clean.json     # Processed JSON validation manifest (Generated)
```

---

## 🚀 The Pipeline (How to Run)

### 1. Data Preparation & Cleaning
Corrupted audio files cause silent Hugging Face crashes. This script validates headers and removes broken files cleanly:
```bash
python clean_manifests.py
```

### 2. Base Whisper Fine-Tuning (LibriSpeech)
Trains the Whisper decoder on the clean dataset to adapt to strict acoustic boundaries (stripping NLP hallucinated punctuation):
```bash
python train_hf_whisper.py --percentage 100
```

### 3. Continual Learning: Indian Accent Adaptation
Loads the model generated in Step 2 and utilizes Continual Learning on the Hugging Face `swastik17/nptel_109106147` dataset to bias the acoustic model toward Indian English phonetics:
```bash
python train_indian_accent.py --percentage 100
```

### 4. Evaluation & Metrics
Evaluates the final models against the unseen validation dataset splits to calculate aggregate Word Error Rates (WER):
```bash
# Evaluate Base LibriSpeech metrics
python inference_test.py --batch_test --percentage 100

# Evaluate Indian Accent metrics
python evaluate_indian_accent.py --samples 0
```

### 5. 🎤 Live Microphone X-Factor Test
Test the domain adaptation yourself in real-time! This script queries your local audio devices, downsamples native frequencies to 16kHz, and runs parallel inference against the Base vs Tuned model:
```bash
python test_microphone.py
```