# Model card: xlsr300m-speech-probe v1

## Summary

| | |
|---|---|
| Task | Binary classification: is the speech in a clip synthetic (text-to-speech or voice conversion)? |
| Architecture | Frozen `facebook/wav2vec2-xls-r-300m` (Apache-2.0); mean and standard deviation over time of hidden layers 4, 6 and 8 for each 4 s window (6,144 features), standardised; L2-regularised logistic regression (C = 0.001, balanced class weights); clip score = mean window logit over windows with speech; Platt calibration |
| Input | Any audio the decoder accepts, mixed to mono and resampled to 16 kHz. Leading and trailing silence is trimmed; speech is cut into 4 s windows with a 2 s hop (shorter clips are repeated to 4 s). At most 150 windows per file |
| Output | Calibrated P(synthetic) per clip and per window (timeline); decision threshold 0.351; bands 0.323 / 0.589 |
| Weights | `src/mediaforensics/weights/xlsr300m-speech-probe-v1/` (safetensors + JSON, 78 KB; the encoder is downloaded from Hugging Face, and only its first 8 of 24 transformer layers are run) |
| Licence | Code MIT. Probe weights **CC BY-NC 4.0**, inherited from MLAAD; the other training data is ODC-By 1.0 (ASVspoof), CC BY 4.0 (LibriSpeech) and CC BY / CC BY-SA (People's Speech) |

<!-- RESULTS:START -->
## Results

Clip-level metrics; file forensics are off. Every number below comes from data
the probe never saw in training, and nothing in the test sets was used to choose
features, `C`, the threshold or the bands. 95% intervals are from 200 bootstrap
resamples of clips.

| Evaluation set | Clips (real / fake) | ROC-AUC (95% CI) | EER (95% CI) | Fakes caught at 5% FPR | Real flagged | Fakes caught |
|---|---|---|---|---|---|---|
| Validation: held-out speakers + systems not used for training | 3,435 (1,625 / 1,810) | 0.994 (0.992-0.996) | 3.0% (2.4-3.4%) | 98.3% | 3.6% | 98.0% |
| &nbsp;&nbsp;of which: systems not used for training | 2,035 (1,225 / 810) | 0.988 (0.983-0.992) | 4.0% (3.2-5.0%) | 96.7% | 4.4% | 96.7% |
| **In-the-Wild** (real-world deepfakes of 58 public figures) | 5,994 (3,743 / 2,251) | **0.981 (0.978-0.985)** | **6.4% (5.8-7.0%)** | 92.7% | 4.4% | 92.0% |
| MLAAD English: 15 held-out TTS systems | 2,174 (675 / 1,499) | 0.999 (0.999-1.000) | 1.3% (1.0-2.0%) | 99.5% | 1.2% | 98.3% |
| MLAAD German: 15 systems (no German in training) | 1,566 (738 / 828) | 0.978 (0.968-0.985) | 5.5% (4.3-7.1%) | 94.2% | 3.9% | 94.0% |
| ASVspoof 5: held-out attacks A25-A32 (with codec conditions) | 640 (298 / 342) | 0.981 (0.971-0.989) | 6.7% (4.8-9.1%) | 87.4% | 14.8% | 97.1% |
| ASVspoof 2019 LA: held-out systems A10, A17-A19 | 810 (374 / 436) | 0.790 (0.763-0.816) | 29.3% (26.5-32.7%) | 44.0% | 5.1% | 44.0% |
| ASVspoof 2019 LA: training systems, unseen speakers | 576 (374 / 202) | 0.995 (0.991-0.999) | 3.5% (1.5-5.4%) | 97.0% | 5.1% | 97.5% |
| LibriSpeech test-clean/other (real only) | 600 | - | - | - | 0.2% | - |
| People's Speech test (real only: lectures, meetings, radio) | 400 | - | - | - | 3.8% | - |

"Real flagged" is the false-positive rate at the decision threshold (0.351);
"Fakes caught" the true-positive rate there. In-the-Wild is a 60-row-group
random sample (5,994 of 31,779 clips). Full tables, per-system charts, codec
conditions and shortcut checks: [evaluation/audio/README.md](evaluation/audio/README.md).

### Decision bands

| Set | Likely synthetic (>= 0.589): share, precision | Inconclusive | No indicators (<= 0.323): share, precision |
|---|---|---|---|
| Validation | 51.7%, 98.1% | 1.7% | 46.6%, 97.7% |
| In-the-Wild | 34.1%, 96.3% | 3.5% | 62.4%, 95.5% |
| MLAAD English held-out | 67.2%, 99.8% | 1.1% | 31.6%, 96.8% |
| MLAAD German | 49.5%, 98.1% | 2.5% | 48.0%, 93.5% |
| ASVspoof 5 held-out | 55.6%, 91.9% | 4.1% | 40.3%, 96.5% |
| ASVspoof 2019 held-out | 20.5%, 95.8% | 7.2% | 72.3%, **60.2%** |

### Robustness to lossy re-encoding

The same test clips after one random MP3 (32-192 kbit/s), AAC (48-160 kbit/s)
or Opus (12-64 kbit/s) round trip per clip, as on messaging apps:

| Set | EER: original → re-encoded | Real flagged | Fakes caught |
|---|---|---|---|
| MLAAD English held-out (2,174 clips) | 1.3% → 2.0% | 1.2% → 2.4% | 98.3% → 98.3% |
| MLAAD German (1,566) | 5.5% → 5.6% | 3.9% → 4.1% | 94.0% → 93.6% |
| ASVspoof 2019 held-out (810) | 29.3% → 31.0% | 5.1% → 6.1% | 44.0% → 43.8% |
| ASVspoof 2019 seen systems (576) | 3.5% → 3.5% | 5.1% → 6.1% | 97.5% → 97.5% |
| People's Speech, real only (400) | - | 3.8% → 4.0% | - |

Classic codecs cost about one point of false positives; neural codecs are a
different matter (see the limitations).

"Likely synthetic" is reliable everywhere (92-99.8% precision). "No
indicators" is not proof of authenticity: on the ASVspoof 2019 held-out voice-
conversion systems, 40% of clips in that band are fake. The inconclusive band
is narrow (1-7%) because validation separates well; scores near the threshold
deserve the same caution as the inconclusive band.
<!-- RESULTS:END -->

## Training data

Rows were sampled as random parquet row groups (seeded; plans saved in
`$MF_DATA_DIR/audio/raw/<source>/plan.json`). Speakers (books for MLAAD and
M-AILABS, recordings for People's Speech) never appear in two splits.

| Source | Training clips | Content |
|---|---|---|
| ASVspoof 2019 LA (eval partition) | 750 real / 799 fake | VCTK speakers; systems A07-A09, A11, A12, A14-A16 |
| ASVspoof 5 (eval partition) | 624 real / 441 fake | MLS speakers; attacks A17-A22; codec conditions C01-C11 on both classes |
| MLAAD-tiny (English) | 1,719 real / 2,053 fake | M-AILABS audiobooks; 36 TTS systems from 2019-2025 (XTTS-style, VITS, Bark-small, Cartesia, Resemble, MiniMax, Kokoro, VibeVoice, ...) |
| LibriSpeech | 1,200 real | train-clean-100, train-other-500 |
| People's Speech | 1,000 real | archive.org lectures, meetings, radio, interviews |
| **Total** | **5,293 real / 3,293 fake (8,586 clips, 12,227 windows)** | **50 spoof systems** |

**Augmentation** (training view only, identical for both classes, after
trimming silence): band limiting via 8-44.1 kHz (p=0.15), synthetic room
reverberation RT60 0.2-0.9 s (p=0.15), white/pink noise 15-40 dB SNR (p=0.25),
gain -20..+6 dB with clipping (p=0.2), MP3 32-192 / AAC 48-160 / Opus 12-64
kbit/s re-encoding (p=0.5).

**Validation** (model selection, Platt scaling, threshold, bands): held-out
speakers of the training systems plus **systems never used for training**
(ASVspoof 2019 A13; ASVspoof 5 A23, A24; 13 MLAAD systems such as F5-TTS,
FishTTS, Bark, SpeechT5, Griffin-Lim, OpenVoice V2), so selection rewards
generalisation without looking at a test set.

## Evaluation data

| Set | What it tests |
|---|---|
| In-the-Wild (Müller et al., Interspeech 2022) | Real and deepfaked speech of politicians and celebrities from online video: different speakers, recording conditions, background noise and generation tools from anything in training |
| MLAAD English held-out | 15 TTS systems not in training (FireRedTTS-2.0, Indri, Kitten-TTS 0.1, VibeVoice 1.5B, OpenAudio S1 Mini, OuteTTS, Qwen2.5-Omni, SoulX-Podcast, Step-Audio-EditX, Supertonic, VoxCPM-1.5, MiniMax 2.6-HD, OptiSpeech, Orpheus, Parler-TTS Large). Some are newer versions of trained families (Kitten-TTS 0.2, VibeVoice Large, MiniMax 02-Turbo, Parler Mini are in training) |
| MLAAD German | 15 German TTS systems and German M-AILABS speech: a language the probe never saw (the encoder was pretrained on 128 languages) |
| ASVspoof 5 held-out | Attacks A25-A32, on held-out MLS speakers, with the challenge's codec conditions |
| ASVspoof 2019 held-out | A10 (Tacotron 2 + WaveRNN), A17 (VAE voice conversion), A18 (i-vector VC with an MFCC vocoder), A19 (spectral-filtering VC, same as training system A06) |
| LibriSpeech, People's Speech | Real speech only: how often real recordings are flagged |

## Feature ablation

The same probe on other encoder layers and pooling (ROC-AUC; full table in
[evaluation/audio/ablation.md](evaluation/audio/ablation.md)). The selected
row is the best on validation-only systems; test columns were not used to choose.

| Features | Val-only systems | ASVspoof 2019 held-out | ASVspoof 5 held-out | MLAAD held-out | In-the-Wild |
|---|---|---|---|---|---|
| Last layer (24) only | 0.975 | 0.744 | 0.953 | 0.973 | 0.937 |
| Layer 12 only | 0.971 | 0.719 | 0.982 | 0.989 | 0.952 |
| Layer 6 only | 0.986 | 0.828 | 0.966 | 0.998 | 0.975 |
| Layers 6, 12, 18, 24 | 0.985 | 0.774 | 0.977 | 0.996 | 0.978 |
| Layers 3, 6, 9, mean only | 0.984 | 0.768 | 0.984 | 0.997 | 0.981 |
| **Layers 4, 6, 8, mean + std (used)** | **0.988** | **0.790** | **0.981** | **0.999** | **0.981** |
| Layers 2-8 (every 2) | 0.988 | 0.802 | 0.983 | 0.999 | 0.983 |

Lower and middle layers carry the signal; the last layer, which XLS-R
pretraining pushes towards phonetic content, generalises worst (In-the-Wild
0.937). Mean and standard deviation together beat either alone. Using layers
up to 8 also means 16 of the 24 transformer blocks are never computed.

## Shortcut checks

How well would one clip property alone separate real from fake (ROC-AUC on the
raw decoded files; 0.5 = no information)?

| Corpus (training split) | Leading silence | Trailing silence | Duration | Level | Native rate | Codec |
|---|---|---|---|---|---|---|
| ASVspoof 2019 LA | **0.96** | 0.66 | 0.61 | 0.60 | 0.50 | 0.50 |
| ASVspoof 5 | 0.51 | 0.53 | 0.50 | 0.60 | 0.50 | 0.56 |
| MLAAD | **0.94** | **0.83** | 0.53 | 0.68 | 0.50 | 0.50 |

Silence is a strong shortcut in ASVspoof 2019 and MLAAD, so it is trimmed
before scoring in training and inference. On the test split, the probe's score
barely follows leading silence among real clips (correlation 0.07 for
ASVspoof 2019, 0.09 for In-the-Wild, -0.24 for MLAAD). Every corpus is 16 kHz
in these mirrors, so the native sample rate carries no information; windows are
standardised, so level matters only through clipping. In-the-Wild's duration
and level reach 0.62-0.65 alone, against the probe's 0.981.

## Runtime and agreement

Features for training and evaluation were computed with OpenVINO FP16 on the
Intel Iris Xe iGPU. XLS-R has a few "massive activation" dimensions whose
squared deviations overflow FP16, so the pooled standard deviation is computed
as s·sqrt(mean((d/s)²)) with s the largest deviation per dimension (exact in
real arithmetic). On 24 real clips, FP16 GPU features were within 4.0% (means)
and 2.0% (standard deviations) of PyTorch FP32. Serving defaults to OpenVINO on
an Intel GPU when available and PyTorch FP32 otherwise (Docker, CI). On 30
held-out clips (In-the-Wild and MLAAD, real and fake) the two runtimes' clip
probabilities differed by at most 0.031 (mean 0.004), 29 of 30 fell in the same
band, and both classified all 30 correctly.

Speed on the i7-12700H with the encoder truncated after block 8: PyTorch CPU
scores 143 s of speech (57 windows) in 19 s, about 7× real time; a 10-minute
file (at most 150 windows) takes under a minute.

## Known limitations

* **Voice conversion that edits real recordings.** ASVspoof 2019 A18 (17.8%
  caught at the threshold) and A19 (15.9%) are mostly missed; A17 is caught 55%
  of the time and A10 (TTS) 90%. Systems that filter or re-synthesise a real
  speaker's recording keep much of its natural texture.
* **Neural-codec compression of real speech.** In ASVspoof 5, real speech under
  conditions C04 and C07 (the conditions that apply the EnCodec neural codec
  in the ASVspoof 5 evaluation plan) is flagged about half the time (50% and
  53%), against 5-24% for MP3, Opus, AMR, Speex and M4A conditions and 7% for
  uncompressed speech. Neural codecs resynthesise audio the way vocoders do.
  This is the main cause of the 14.8% false-positive rate on that set.
* **Old or unusual vocoders.** Griffin-Lim (German) is caught 33% of the time;
  its English counterpart was only in validation. VoxCPM-1.5 (85%) and
  MiniMax 2.6-HD (95%) are the weakest held-out MLAAD systems.
* **Real-world recordings.** 4.4% of real In-the-Wild clips and 3.8% of People's
  Speech clips are flagged, against 0.2% of clean read LibriSpeech. Noise,
  music beds and heavy compression push real speech upwards.
* **Languages and speakers.** Training is English only; German was tested and
  works (EER 5.5%), other languages were not. Children's voices, singing,
  whispered and overlapping speech were not tested.
* **Partial fakes.** The clip score averages 4 s windows; a short synthetic
  phrase spliced into real speech can be diluted. The timeline shows window
  scores, but window-level accuracy was not measured.
* **Replay.** Synthetic speech played through a loudspeaker and re-recorded was
  not tested (ASVspoof physical access is out of scope).
* **Sample sizes.** Held-out ASVspoof sets have 640-810 clips, so their
  intervals are a few points wide. In-the-Wild is a 19% sample of the corpus.

## Intended use

Triage of recordings that may contain cloned or synthesised voices, as one
input to a human review, together with provenance (C2PA, metadata), context
and listening. The timeline points reviewers at the passages worth hearing.

**Not for:** automated decisions about people (hiring, benefits, policing),
authenticating speakers (this is not a speaker-verification system), or proof
in disputes. A low score does not show that a recording is authentic.

## Ethical considerations

* False positives can hurt real people: a genuine recording called "likely
  synthetic" can be used to dismiss real evidence. Report the band, not a bare
  probability, and treat neural-codec or heavily processed audio with care.
* Accuracy differs by language, recording conditions and speaker groups; see
  the limitations.
* The training corpora are public-domain audiobooks, crowdsourced read speech,
  archive.org recordings and public anti-spoofing benchmarks. In-the-Wild
  contains real and deepfaked speech of public figures and is used for
  evaluation only.
