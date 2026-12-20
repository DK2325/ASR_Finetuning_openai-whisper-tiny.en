# Results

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
