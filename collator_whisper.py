import torch
from dataclasses import dataclass
from typing import Any, Dict, List, Union

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """
    Data collator that dynamically converts audio waveforms to Mel-Spectrograms (Whisper)
    as well as dynamically padding both the inputs and labels on-the-fly.
    """
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        
        input_features = []
        label_features = []

        # Process exactly the batch we need lazily, saving massive RAM
        for feature in features:
            audio_array = feature["audio"]["array"]
            # 1. Convert to Spectrogram Image (Fast and small memory footprint)
            extracted = self.processor.feature_extractor(
                audio_array, sampling_rate=16000, return_tensors="pt"
            )
            input_features.append({"input_features": extracted.input_features[0]})
            
            # 2. Convert raw strings to Token IDs (Whisper handles punctuation natively)
            tokenized = self.processor.tokenizer(feature["text"])
            label_features.append({"input_ids": tokenized.input_ids})

        # Pad input_features (Spectrograms have fixed lengths in Whisper, but padding handles shorts)
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        # Pad labels dynamically
        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )

        # Replace padding with -100 so PyTorch ignores them in the loss function explicitly
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        batch["labels"] = labels
        return batch
