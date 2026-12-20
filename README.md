# Whisper-tiny for Indian English

Fine-tuning OpenAI's [`whisper-tiny.en`](https://huggingface.co/openai/whisper-tiny.en) (39M parameters)
to transcribe South Asian-accented English better without losing its general English. It ships with
**VoiceScribe**, a small web app that transcribes from the microphone or an uploaded file.

**In short:** word error rate drops from 22.4% to 17.6% on unseen Common Voice speakers (South Asian
English), and from 16.8% to 15.9% on Svarah, an independent Indian-accent benchmark. The Svarah gain is
modest and, with 76 speaker profiles, not quite statistically certain (see below).

| Model | Good at | Result |
|---|---|---|
| [`whisper-tiny.en-indian-english`](https://huggingface.co/dk2325/whisper-tiny.en-indian-english) | South Asian accents; the main model here (`final` below) | 22.4% to 17.6% WER on Common Voice South Asian English |
| [`whisper-tiny.en-librispeech`](https://huggingface.co/dk2325/whisper-tiny.en-librispeech) | read English only (`audiobooks` below) | 5.5% to 3.8% WER on LibriSpeech test-clean; **worse** on accents |

## Results

<!-- RESULTS:START -->
WER on normalised text (lower is better). Same clips for every model.

| Test set | Clips | `base` | `previous` | `audiobooks` | `final` |
|---|---:|---:|---:|---:|---:|
| Svarah test part (Indian-accented English, human transcripts, speakers never used in training or model selection) | 4,403 | 16.79% | 19.43% | 26.54% | 15.90% |
| Common Voice South Asian English test split (read sentences, unseen speakers) | 3,864 | 22.43% | 23.03% | 27.19% | 17.62% |
| LibriSpeech test-clean (read audiobooks, official test split) | 2,611 | 5.52% | 5.36% | 3.84% | 5.26% |
| LibriSpeech test-other (harder read audiobooks, official test split) | 2,932 | 14.45% | 12.46% | 9.91% | 12.93% |
| NPTEL held-out lectures: agreement with Whisper-large-v2 pseudo-labels, not human transcripts | 712 | 9.95% | 8.22% | 13.26% | 8.86% |

Relative WER change of `final` vs `base`:

- Svarah test part (Indian-accented English, human transcripts, speakers never used in training or model selection): -5.3%
- Common Voice South Asian English test split (read sentences, unseen speakers): -21.4%
- LibriSpeech test-clean (read audiobooks, official test split): -4.7%
- LibriSpeech test-other (harder read audiobooks, official test split): -10.5%
- NPTEL held-out lectures: agreement with Whisper-large-v2 pseudo-labels, not human transcripts: -11.0%

Models: `base` = openai/whisper-tiny.en, `previous` = dk2325/whisper-tiny-indian-accent, `audiobooks` = runs/stage1/final, `final` = runs/indian_blend/final
<!-- RESULTS:END -->

`previous` is the first version of this project; `audiobooks` is the LibriSpeech-only model described
[below](#what-did-not-work).

### How sure are these gains?

`confidence.py` resamples the test data 4,000 times and reports the 95% range of the change in WER:

| Test set | Change (points) | 95% range | Resampled by |
|---|---:|---:|---|
| Svarah test part | -0.88 | -1.71 to +0.14 | speaker profile |
| Common Voice South Asian English | -4.81 | -5.76 to -4.10 | clip |
| LibriSpeech test-clean | -0.26 | -0.40 to -0.13 | clip |
| LibriSpeech test-other | -1.52 | -2.90 to -0.58 | clip |
| NPTEL (agreement with large-v2) | -1.09 | -1.61 to -0.66 | clip |

On Svarah, 51 of 76 speaker profiles improved, 21 got worse and 4 stayed the same. The range still
touches zero, so that gain is likely but not proven. Ranges resampled by clip are somewhat too narrow,
because clips from one speaker are not independent.

### How the evaluation is set up

- **Normalised WER.** Predictions and references both go through Whisper's English text normaliser
  (case, punctuation, number and spelling differences removed) before scoring, so the score measures
  recognition and not formatting. All models are scored on exactly the same clips.
- **Svarah is the accent benchmark.** AI4Bharat's Svarah has human transcripts and is never trained on. It
  is split by speaker profile: a third of the clips ("dev") chose the settings and the checkpoint, and the
  other speakers ("test") gave the final score. Scores are therefore not comparable with published
  full-set numbers.
- **Common Voice test speakers are unseen**, but the recordings are the same kind as the training data
  (short sentences read aloud), so this is the easier of the two accent tests.
- **The NPTEL row is not accuracy.** NPTEL's transcripts are Whisper-large-v2 output, so it measures
  agreement with large-v2. It is split by lecture video, but test lectures share lecturers with training,
  and `previous` has heard most of the test lectures.
- LibriSpeech scores use the official test sets. Clips over 30 s (Whisper's input window) are excluded;
  the count is in `results/results.json`.

## How the model was made

Training data, mixed together from the start:

| Source | Clips available | Role |
|---|---:|---|
| [Common Voice 26.0, South Asian English](https://mozilladatacollective.com/datasets/cmrt70sar001umm07jwxzhw89) | 64,729 (93.8 h, 2,270 speakers, at most 500 clips each) | accents, human-checked text |
| [NPTEL lectures](https://huggingface.co/datasets/swastik17/nptel_109106147) | 5,458 | lecture speech, Whisper-large-v2 transcripts |
| LibriSpeech `train-other-500` with [LibriSpeech-PC](https://www.openslr.org/145/) punctuation | 15% of the rest | keeps general English |

Three short pilot runs (25,600 clips each) were compared on the Svarah dev speakers before paying for a full
run. The final model is the best of the pilots, the full run and their weight averages with the original:

| Run | Svarah dev WER |
|---|---:|
| Original `whisper-tiny.en` | 16.98% |
| Pilot: learning rate 3e-5 | 17.60% |
| Pilot: learning rate 1e-5 | 16.43% |
| Full run: 1e-5 with NPTEL, 3 epochs | 16.46% |
| Pilot: 1e-5 with NPTEL | 16.12% |
| **75% of that pilot + 25% original weights (released)** | **15.73%** |

The released weights come from step 200 of that pilot, so they were trained on only 12,800 clips. The much
longer full run was better on LibriSpeech dev but not on Indian accents.

## What did not work

**Audiobooks first, accents second.** An earlier recipe fine-tuned on 132,133 LibriSpeech clips, then on
NPTEL. It looked good on LibriSpeech and made Indian accents much worse:

| Model | LibriSpeech test-clean | Svarah, all 6,656 clips |
|---|---:|---:|
| Original | 5.52% | 16.85% |
| After LibriSpeech | 3.84% | 26.72% |
| After LibriSpeech, then NPTEL | 4.40% | 23.94% |

Forgetting was tracked on LibriSpeech only, so nothing showed the problem until the final test. Error counts
showed real mishearing, not repeated text. The current recipe checks accents during training.

**The first version** of this project reported a WER drop from 28.13% to 7.38%. An audit found problems that
made those numbers unreliable:

| Problem in v1 | Effect | Fix |
|---|---|---|
| Labels kept `<\|startoftranscript\|>` and the model added it again | Trained on a doubled start token that never appears at inference | Collator drops the duplicate token |
| WER computed on raw text | The base model was penalised for punctuation and capitals, which inflated the reported improvement | Whisper text normaliser on both sides |
| Lower-case, unpunctuated training text | The model stopped producing punctuation and capitals | Punctuated targets |
| NPTEL split clip by clip at random | Clips from the same lecture in both train and test | Split by lecture video, plus the external Svarah test set |
| Encoder frozen to fit 4 GB of VRAM | Accent adaptation, which mostly happens in the encoder, was blocked | Full fine-tuning on a 16 GB GPU |
| `suppress_tokens` cleared | Non-speech tokens (e.g. music symbols) no longer suppressed | Whisper's defaults kept |
| No validation during training | Last checkpoint used, good or bad | Validation WER every N steps, best checkpoint kept |
| Hard-coded Windows paths and manifests | Not reproducible on another machine | Pinned datasets, loaded by split |
| Web demo served the original model | The demo did not show the fine-tuned model | Server loads the fine-tuned model |

## Repository layout

```
asr/
  common_voice.py  Common Voice South Asian English: download, check, load
  data.py          LibriSpeech(-PC), NPTEL and Svarah loaders, evaluation sets
  collator.py      batch collation: log-mel features + labels
  metrics.py       normalised WER
train.py           training (validation + best checkpoint); also the earlier two-stage recipe
select_pilot.py    compares the pilot runs, stops when none beats the original model
blend.py           weight averages with the original model, picks the best candidate
run_eval.py        evaluates several models on all test sets, writes results/ and the table above
confidence.py      95% ranges for the improvements
push_to_hub.py     uploads the model with a model card generated from the results
scripts/
  aws_train.sh     all of the above in one run on an AWS GPU instance
results/           scores, ranges and training summaries of the released models
tests/             checks for labels, data handling, splits, model selection and WER
server.py          VoiceScribe backend (FastAPI) + serves the web page
web/               VoiceScribe front end
mic_demo.py        terminal demo: original vs fine-tuned model on your microphone
```

Run the tests with `pip install pytest && python -m pytest tests`.

## Training on AWS

The whole pipeline runs on one GPU instance. It ran on a `g4dn.2xlarge` (NVIDIA T4 16 GB, 8 vCPU, fp16) with
the *Deep Learning OSS Nvidia Driver AMI GPU PyTorch* image and took about 3 hours.

You need two free accounts: Hugging Face, with the terms of
[Svarah](https://huggingface.co/datasets/ai4bharat/Svarah) accepted, and Mozilla Data Collective, with the terms
of the Common Voice dataset above accepted and an API key.

```bash
# on the instance (Amazon Linux 2023; use apt instead of dnf on Ubuntu)
sudo dnf install -y git tmux
git clone https://github.com/DK2325/ASR_Finetuning_openai-whisper-tiny.en.git
cd ASR_Finetuning_openai-whisper-tiny.en
bash scripts/aws_train.sh setup                       # Python environment + packages
source ~/asr-venv/bin/activate && hf auth login
tmux new -s train                                     # survives SSH disconnects (reattach: tmux attach -t train)
SHUTDOWN=1 HF_REPO=<user>/whisper-tiny.en-indian-english bash scripts/aws_train.sh
```

It asks for the Mozilla key, checks access before anything expensive, and stops after the pilots if none beats
the original model on Indian accents. `SHUTDOWN=1` stops the instance when the run ends (also on failure).
`HF_REPO` uploads to a **private** Hub repo, and only if the model beats the original on the Svarah test part.

`train.py --help` lists every option (learning rate, batch size, `--with_nptel`, `--max_per_speaker`,
`--freeze_encoder` for small GPUs, `--max_steps` / `--max_train_samples` for quick tests).

## Running VoiceScribe locally

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or the CPU build
pip install -r requirements-app.txt
python server.py --model dk2325/whisper-tiny.en-indian-english          # or a local model folder
# open http://127.0.0.1:8000
```

`python mic_demo.py --model <same model>` compares the original and fine-tuned model live in the terminal.

## Limitations

- Most training audio is read aloud, so natural conversation is less well covered. Noisy and code-switched
  (Hinglish) speech were not evaluated.
- WER on Svarah is still about 16%. whisper-tiny is one of the smallest Whisper models; larger ones are
  considerably more accurate.
- The Common Voice accent label is chosen by the speakers themselves and covers India, Pakistan and Sri Lanka
  together.

## Data and licences

- Model weights derive from `openai/whisper-tiny.en` (Apache 2.0).
- Common Voice 26.0 South Asian English: CC0-1.0. Its terms forbid identifying speakers and re-hosting the data.
- LibriSpeech and LibriSpeech-PC: CC BY 4.0.
- NPTEL lectures via `swastik17/nptel_109106147`: see the dataset page for terms.
- Svarah (AI4Bharat, CC BY 4.0): gated; used for model selection and evaluation, never for training.
