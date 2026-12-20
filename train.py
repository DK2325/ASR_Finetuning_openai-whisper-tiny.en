"""Fine-tune Whisper.

--stage indian  (the recipe behind the current model)
    South Asian English from Common Voice (thousands of speakers, human-checked text), plus a
    little LibriSpeech so general English is not forgotten, starting from the original model.
    The checkpoint with the lowest WER on the Svarah dev speakers is kept.

The two stages below are the earlier recipe, kept so its results can be reproduced.

Stage 1  --stage librispeech
    General English fine-tuning on LibriSpeech, using LibriSpeech-PC targets
    (punctuation and casing restored) so the model keeps producing readable text.

Stage 2  --stage nptel
    Indian-English adaptation on NPTEL lectures (split by lecture video). A slice
    of LibriSpeech is replayed alongside it (--replay_fraction) to limit
    forgetting of general English.

During training the model is evaluated every --eval_steps on a held-out
validation set with normalised WER, and the best checkpoint is kept.

Examples
    python train.py --stage indian --output_dir runs/indian
    python train.py --stage librispeech --output_dir runs/stage1
    python train.py --stage nptel --init_model runs/stage1/final --output_dir runs/stage2
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from datasets import concatenate_datasets
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from asr.collator import WhisperCollator
from asr.common_voice import load_common_voice
from asr.data import load_librispeech, load_nptel, load_svarah
from asr.metrics import normalized_wer

STAGE_DEFAULTS = {
    "indian": dict(lr=1e-5, epochs=3.0, batch_size=32, grad_accum=2, warmup_steps=300, eval_steps=300, eval_samples=0,
                   replay_fraction=0.15, spec_augment=True),
    # learning rates follow the Whisper fine-tuning guidance for the tiny model
    "librispeech": dict(lr=3.75e-5, epochs=2.0, batch_size=32, grad_accum=2, warmup_steps=500, eval_steps=500, eval_samples=1000,
                        replay_fraction=0.0, spec_augment=False),
    "nptel": dict(lr=1e-5, epochs=5.0, batch_size=32, grad_accum=1, warmup_steps=100, eval_steps=100, eval_samples=0,
                  replay_fraction=0.2, spec_augment=False),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=STAGE_DEFAULTS, required=True)
    p.add_argument("--init_model", default="openai/whisper-tiny.en", help="Model to start from (Hub id or local folder).")
    p.add_argument("--processor", default="openai/whisper-tiny.en", help="Tokenizer / feature extractor source.")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--train_split", default="train.other.500", help="[librispeech] LibriSpeech training split.")
    p.add_argument("--replay_fraction", type=float,
                   help="[indian, nptel] LibriSpeech clips to mix in, as a fraction of the other training clips.")
    p.add_argument("--max_per_speaker", type=int, default=500, help="[indian] Common Voice clips per speaker (0 = all).")
    p.add_argument("--with_nptel", action="store_true", help="[indian] Also train on the NPTEL lectures (pseudo-labels).")
    p.add_argument("--spec_augment", action=argparse.BooleanOptionalAction, default=None,
                   help="Mask random time and frequency bands of the input during training.")
    p.add_argument("--replay_split", default="train.other.500", help="[indian, nptel] LibriSpeech split used for replay.")
    p.add_argument("--forgetting_eval_samples", type=int, default=500,
                   help="[indian, nptel] LibriSpeech dev-other clips also evaluated during training, to track forgetting (0 = off).")
    p.add_argument("--lr", type=float)
    p.add_argument("--epochs", type=float)
    p.add_argument("--batch_size", type=int)
    p.add_argument("--grad_accum", type=int)
    p.add_argument("--warmup_steps", type=int)
    p.add_argument("--eval_steps", type=int)
    p.add_argument("--eval_samples", type=int, help="Validation clips used during training (0 = all).")
    p.add_argument("--max_steps", type=int, default=-1, help="Stop after this many steps (for quick tests).")
    p.add_argument("--max_train_samples", type=int, default=0, help="Use only this many training clips (for quick tests).")
    p.add_argument("--freeze_encoder", action="store_true", help="Train the decoder only (needed on small GPUs).")
    p.add_argument("--workers", type=int, default=None, help="DataLoader worker processes (default: CPU cores - 2; 0 on Windows).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_resume", action="store_true", help="Ignore checkpoints already in output_dir.")
    args = p.parse_args()

    for key, value in STAGE_DEFAULTS[args.stage].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.workers is None:
        args.workers = 0 if os.name == "nt" else max(0, min(14, (os.cpu_count() or 2) - 2))
    return args


class EvaluateAtLastStep(TrainerCallback):
    """The Trainer saves at the last step but evaluates only every eval_steps, so the end
    of training (lowest learning rate) could never be chosen as the best checkpoint.
    Evaluate there as well; the evaluation runs before that save."""

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= state.max_steps and state.global_step % args.eval_steps != 0:
            control.should_evaluate = True
        return control


def build_datasets(args):
    if args.stage == "librispeech":
        train = load_librispeech(args.train_split, punctuated=True)
        val = load_librispeech("validation.other", punctuated=True)
    elif args.stage == "indian":
        train = load_common_voice("train", max_per_speaker=args.max_per_speaker)
        if args.with_nptel:
            train = concatenate_datasets([train, load_nptel("train")])
        if args.replay_fraction > 0:
            # every tenth file of the split (3.3 of 30 GB) holds more than enough clips
            replay = load_librispeech(args.replay_split, punctuated=True, files="*0.parquet")
            n_replay = min(len(replay), int(len(train) * args.replay_fraction))
            print(f"Mixing in {n_replay} LibriSpeech clips alongside {len(train)} others")
            train = concatenate_datasets([train, replay.shuffle(seed=args.seed).select(range(n_replay))])
        val = load_svarah("dev")
    else:
        train = load_nptel("train")
        if args.replay_fraction > 0:
            replay = load_librispeech(args.replay_split, punctuated=True)
            n_replay = min(len(replay), int(len(train) * args.replay_fraction))
            replay = replay.shuffle(seed=args.seed).select(range(n_replay))
            print(f"Replaying {n_replay} LibriSpeech clips alongside {len(train)} NPTEL clips")
            train = concatenate_datasets([train, replay])
        val = load_nptel("validation")

    if args.max_train_samples:
        train = train.shuffle(seed=args.seed).select(range(min(args.max_train_samples, len(train))))
    if args.eval_samples and args.eval_samples < len(val):
        val = val.shuffle(seed=args.seed).select(range(args.eval_samples))

    # The first set picks the best checkpoint. A LibriSpeech set is tracked alongside it,
    # so any forgetting of general English shows up in the logs.
    evals = {"svarah_dev" if args.stage == "indian" else args.stage: val}
    if args.stage != "librispeech" and args.forgetting_eval_samples:
        general = load_librispeech("validation.other", punctuated=True)
        n = min(args.forgetting_eval_samples, len(general))
        evals["librispeech"] = general.shuffle(seed=args.seed).select(range(n))
    return train, evals


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported(including_emulation=False)
    if cuda and torch.cuda.get_device_capability()[0] >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"Device: {torch.cuda.get_device_name(0) if cuda else 'CPU'} | bf16={bf16} | workers={args.workers}")

    processor = WhisperProcessor.from_pretrained(args.processor)
    model = WhisperForConditionalGeneration.from_pretrained(args.init_model)
    model.config.apply_spec_augment = args.spec_augment  # only active in training mode
    model.config.mask_feature_prob = 0.05 if args.spec_augment else 0.0
    if args.freeze_encoder:
        model.freeze_encoder()
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.init_model} | trainable parameters: {n_trainable / 1e6:.1f}M")

    train_ds, eval_sets = build_datasets(args)
    select_set = next(iter(eval_sets))
    select_metric = f"eval_{select_set}_wer"
    print(f"Train clips: {len(train_ds)} | validation clips: "
          + ", ".join(f"{name}={len(ds)}" for name, ds in eval_sets.items()))

    collator = WhisperCollator(processor=processor, decoder_start_token_id=model.config.decoder_start_token_id)
    tokenizer = processor.tokenizer

    def compute_metrics(pred):
        pred_ids = np.where(pred.predictions != -100, pred.predictions, tokenizer.pad_token_id)
        label_ids = np.where(pred.label_ids != -100, pred.label_ids, tokenizer.pad_token_id)
        preds = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        refs = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        return {"wer": normalized_wer(preds, refs, tokenizer)}

    try:
        import tensorboard  # noqa: F401
        report_to = ["tensorboard"]
    except ImportError:
        report_to = "none"

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(out),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="linear",
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model=select_metric,
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=225,
        generation_num_beams=1,
        bf16=bf16,
        fp16=cuda and not bf16,
        dataloader_num_workers=args.workers,
        dataloader_persistent_workers=args.workers > 0,
        dataloader_pin_memory=cuda,
        logging_steps=25,
        report_to=report_to,
        remove_unused_columns=False,  # the collator needs the raw audio column
        label_names=["labels"],
        seed=args.seed,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_sets,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[EvaluateAtLastStep()],
        # feature extractor only: passing the tokenizer makes the Trainer overwrite the
        # model's bos_token_id; the full processor is saved with the final model below
        processing_class=processor.feature_extractor,
    )

    def wers(metrics: dict) -> dict:
        return {name: round(metrics[f"eval_{name}_wer"], 4) for name in eval_sets}

    last_ckpt = None if args.no_resume else get_last_checkpoint(str(out))
    wer_before = None
    if last_ckpt:
        print(f"Resuming from {last_ckpt}")
    else:
        wer_before = wers(trainer.evaluate())
        print(f"Validation WER before training: {wer_before}")

    t0 = time.time()
    trainer.train(resume_from_checkpoint=last_ckpt)
    train_minutes = (time.time() - t0) / 60

    wer_best = wers(trainer.evaluate())  # the best checkpoint is loaded at this point
    final_dir = out / "final"
    model.config.apply_spec_augment, model.config.mask_feature_prob = False, 0.0  # training-only settings
    trainer.save_model(str(final_dir))
    processor.save_pretrained(str(final_dir))

    summary = {
        "stage": args.stage,
        "init_model": args.init_model,
        "args": vars(args),
        "train_clips": len(train_ds),
        "validation_clips": {name: len(ds) for name, ds in eval_sets.items()},
        "selection_metric": select_metric,
        "trainable_parameters": n_trainable,
        "global_steps": trainer.state.global_step,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "validation_wer_before": wer_before,
        "validation_wer_best": wer_best,
        "precision": "bf16" if bf16 else "fp16" if cuda else "fp32",
        "train_minutes": round(train_minutes, 1),
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDone. Validation WER before: {wer_before} | best checkpoint: {wer_best}")
    print(f"Model saved to {final_dir}")
    if wer_before and wer_best[select_set] >= wer_before[select_set]:
        print(f"WARNING: no checkpoint beat the starting model on {select_set} "
              "(try a lower --lr or fewer --epochs).")


if __name__ == "__main__":
    main()
