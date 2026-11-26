# Audio: synthetic speech and voice-clone detection

The audio phase detects text-to-speech (TTS) and voice-conversion (VC)
deepfakes. It mirrors the image design: a **frozen self-supervised encoder**,
**pooled multi-layer features**, a **calibrated linear probe** with decision
bands, and **file forensics** whose evidence shifts the score by fixed,
documented weights. Results, metrics and limitations are in
[MODEL_CARD_AUDIO.md](MODEL_CARD_AUDIO.md); full tables in
[evaluation/audio/](evaluation/audio/README.md).

**Headline (held-out data only):** In-the-Wild ROC-AUC 0.981, EER 6.4% (5,994
clips); 15 unseen MLAAD TTS systems ROC-AUC 0.999; German (no German in
training) 0.978; ASVspoof 5 unseen attacks 0.981; ASVspoof 2019 unseen voice
conversion 0.790. Real speech flagged: 0.2% (LibriSpeech), 3.8% (People's
Speech), 4.4% (In-the-Wild). The weak spots, voice conversion of real
recordings and neural-codec compression of real speech, are in the model card.

It is a plug-in package (`src/mediaforensics/audio/`) mounted by
[`plugins.py`](../src/mediaforensics/plugins.py): the REST routes live under
`/api/v1/audio` and the CLI under `mediaforensics audio ...`. No shared module
was changed except the `audio` extra in `pyproject.toml`.

## Pipeline

```
bytes ──► sniff container ──► decode (libsndfile / FFmpeg) ──► 16 kHz mono ──► SHA-256
            │ magic bytes         │ ≤ 50 MB, ≤ 10 min, ≤ 8 channels,
            │ only                │ enforced while decoding
            ▼                     ▼
      tags, RIFF text, XMP,    trim leading/trailing silence ──► 4 s windows, 2 s hop
      C2PA ──► file evidence       (speech-energy ratio per window)
                    │                          │
                    │            frozen wav2vec 2.0 XLS-R (300M), blocks 1-8 ──► mean + std
                    │            of layers 4, 6, 8 ──► standardise ──► logistic regression
                    │                          │
                    │            window logits ──► timeline;  clip logit = mean over
                    │            windows with speech ──► Platt ──► P(synthetic)
                    ▼                          ▼
                 fusion (shared weights; declarations decide) ──► verdict + bands
```

| Module | Role |
|---|---|
| `decode.py` | Container sniffing, safe decoding, limits, resampling, tags |
| `forensics.py` | Encoder/software tags, TTS and voice-cloning tool names, recorder tags, RIFF `LIST/INFO`/`bext`/`iXML`, XMP, C2PA |
| `preprocess.py` | Silence trimming, windows, speech-activity ratio |
| `backbone.py` | `SpeechBackbone`: any wav2vec2-style encoder on PyTorch or OpenVINO, pooled statistics of chosen layers |
| `detector.py` | `SpeechDetector`: probe + feature spec (`audio.json`), timeline, clip score |
| `fusion.py` | Verdict from detector score and file evidence |
| `analyzer.py` | `AudioAnalyzer.analyze(bytes)`; `score_waveform(samples, rate)` for video soundtracks |
| `api.py`, `cli.py`, `report.py` | REST routes, Typer commands, PDF report |
| `datasets.py`, `extract.py`, `augment.py`, `train.py`, `evaluate.py`, `ablation.py`, `report_eval.py` | Data sampling, feature caching, training, evaluation |

### Decoding and limits

* The container is identified from its first bytes (WAV/RF64, FLAC, Ogg,
  AIFF, MP3, ADTS AAC, MP4/M4A, WebM/Matroska, AMR, ASF/WMA); anything else is
  rejected with HTTP 415 before a decoder sees it. FFmpeg is told which
  demuxer to use, so it never probes.
* WAV, FLAC, Ogg (Vorbis/Opus) and AIFF are decoded by **soundfile**
  (libsndfile); the rest by **PyAV** (FFmpeg). If libsndfile rejects a file,
  FFmpeg gets one try.
* Limits (`MF_AUDIO_MAX_UPLOAD_MB=50`, `MF_AUDIO_MAX_DURATION_S=600`,
  `MF_AUDIO_MAX_CHANNELS=8`) are checked from headers *and* while decoding, so
  a small file that expands to hours of audio is stopped without allocating it.
* Channels are averaged; audio is resampled to 16 kHz (polyphase filter or
  FFmpeg's resampler).

### Why trim silence

In ASVspoof 2019 LA the length of leading silence alone separates bona fide
from spoofed clips (Müller et al., *Speech is Silver, Silence is Golden*,
2021). Both training and inference trim leading and trailing silence (frames
40 dB below the loudest frame, keeping 0.1 s), and the shortcut checks in the
model card show how much each corpus would leak through silence, duration,
level or sample rate.

### Encoder choice

| Encoder | Licence | Params | OpenVINO iGPU | PyTorch CPU |
|---|---|---|---|---|
| **facebook/wav2vec2-xls-r-300m** (used) | Apache-2.0 | 300M, 24 layers × 1024 | 8.2 windows/s | 2.0 windows/s |
| microsoft/wavlm-base-plus | MIT (unilm repo; no tag on the model card) | 95M, 12 layers × 768 | 18.2 windows/s | 4.2 windows/s |

Throughput is for 4 s windows, batch 8, on the Iris Xe iGPU / i7-12700H.
XLS-R is the front end behind most of the strongest published In-the-Wild
results and was pretrained on 128 languages, so it was chosen despite being
slower. OpenVINO runs a static-shape graph (batch × 4 s): the GPU plug-in is
about 8× slower on a dynamic time axis, and each compiled shape embeds its own
~640 MB copy of the weights, so the detector feeds exactly one shape. Clips
shorter than 4 s are therefore repeated (tiled) to 4 s, as anti-spoofing
baselines do; nothing is zero-padded (padding changes the features of encoders
with group normalisation).

### Features and probe

For each window, every hidden layer is summarised by the **mean and standard
deviation over its frames**. The cache stores all 25 layers in float16, so the
layer/pooling ablation needs no second pass over the audio. The shipped probe
uses **layers 4, 6 and 8, mean + std (6,144 features)**: the best of 16
configurations on *validation-only systems* (AUC 0.988; the last layer alone
reaches 0.975, and 0.937 on In-the-Wild). Because no layer above 8 is used, the
encoder is truncated after block 8, so a third of XLS-R is computed at
inference.

XLS-R has a few "massive activation" dimensions (for example dimension 225 in
layers 9-15) whose squared deviations overflow FP16 on the GPU. The pooled
standard deviation is therefore computed as s·sqrt(mean((d/s)²)), with s the
largest deviation of each dimension: exact in real arithmetic, and every square
stays at most 1. Training follows the image probe exactly: standardised features, L2
logistic regression with balanced class weights, `C` chosen on validation,
Platt scaling, a balanced-accuracy threshold and bands at 2% validation tails.
The probe is fitted on windows; selection, calibration and bands use clip
scores (mean window logit), which is what the product reports.

## Data

Nothing is downloaded whole: parquet mirrors are sampled by row group (100
clips each) over HTTP range requests and stored under
`$MF_DATA_DIR/audio/raw/` (default `~/.cache/mediaforensics/audio`). Runs are
seeded, resumable and recorded in `plan.json`.

| Source | Mirror | Content used | Licence |
|---|---|---|---|
| ASVspoof 2019 LA | `SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA` | 120 of 720 row groups of the evaluation partition: VCTK speakers, systems A07-A19 | ODC-By 1.0 |
| ASVspoof 5 | `SpeechAntiSpoofingBenchmarks/ASVspoof5` | 60 of ~6,800 row groups of the evaluation partition: MLS speakers, attacks A17-A32, codec conditions C01-C11 | ODC-By 1.0 |
| MLAAD-tiny | `mueller91/MLAAD-tiny` | All 64 English and 15 German TTS systems (100 clips each); 3,000 English and 1,320 German M-AILABS bona fide clips | Spoof CC BY-NC 4.0 (MLAAD v8); bona fide M-AILABS licence (BSD-style, attribution) |
| LibriSpeech | `openslr/librispeech_asr` | 22 row groups across train-clean-100, train-other-500, dev and test | CC BY 4.0 |
| People's Speech | `MLCommons/peoples_speech` | 17 row groups of its train ("clean"), validation and test splits: lectures, meetings, radio and interviews from archive.org | CC BY 2.0-4.0 / CC BY-SA 3.0-4.0 (per recording) |
| In-the-Wild | `SpeechAntiSpoofingBenchmarks/InTheWild` | 60 of 318 row groups, ~6,000 clips (evaluation only) | Apache-2.0 per the mirror; CC BY-SA 4.0 per the authors' repository (`mueller91/In-The-Wild`) |

MLAAD's CC BY-NC licence makes the probe weights **non-commercial**, like the
image probe (OpenFake, CC BY-NC 4.0). That is acceptable for this portfolio
project and is recorded in the weights' `config.json`.

**Not used:** WaveFake (vocoder-only, LJSpeech; its HF mirrors are 30 GB
audiofolders without row-group access), the full MLAAD (gated behind a Hub
login), Common Voice (now distributed through the Mozilla Data Collective,
which requires an account). To add them, request access yourself:

* MLAAD: accept the terms at <https://huggingface.co/datasets/mueller91/MLAAD>
  while logged in, then set `HF_TOKEN` in your shell.
* Common Voice: create an account at <https://datacollective.mozillafoundation.org>
  and download a language release.

### Splits

| Role | ASVspoof 2019 LA | ASVspoof 5 | MLAAD English | Used in |
|---|---|---|---|---|
| Seen systems | A07-A09, A11, A12, A14-A16 | A17-A22 | 36 systems | train, val, test |
| Validation-only systems | A13 | A23, A24 | 13 systems | val only |
| Held-out systems | A10, A17, A18, A19 | A25-A32 | 15 systems | test only |

* Speakers (books for MLAAD/M-AILABS) are split 55/15/30 into train/val/test by
  a hash of their id, so no speaker appears in two splits. LibriSpeech uses its
  own train/dev/test speaker split and People's Speech its own split (grouped
  by source recording). MLAAD German and In-the-Wild are test-only.
* Validation therefore mixes unseen speakers of training systems with whole
  systems never seen in training, so `C`, the layer choice, Platt scaling and
  the bands all reward generalisation, without touching any test set.
* Spoofed clips are thinned where they outnumber bona fide ones (up to 9:1 in
  the ASVspoof mirrors); the shares are in `extract.KEEP`.

### Augmentation

Applied to the training view only, with the same probabilities for both
classes, after trimming: band limiting through 8/11.025/22.05/44.1 kHz
(p=0.15), synthetic room reverberation with RT60 0.2-0.9 s (p=0.15), white or
pink noise at 15-40 dB SNR (p=0.25), gain -20..+6 dB with
clipping (p=0.2), and MP3 (32-192 kbit/s), AAC (48-160 kbit/s) or Opus (12-64
kbit/s) re-encoding (p=0.5). A `codec` evaluation view re-encodes test clips
once to measure robustness.

## Running it

```powershell
pip install -e ".[audio,train,openvino]"
```

```powershell
# Analyse a file (CLI); add --report out.pdf for a PDF, --json for the full result
mediaforensics audio analyze speech.mp3
```

```powershell
# REST: the service mounts /api/v1/audio automatically
mediaforensics serve
curl -F "file=@speech.wav" http://127.0.0.1:8000/api/v1/audio/analyze
```

Routes: `POST /api/v1/audio/analyze` (multipart `file`, `?model=false` for
forensics only), `GET /api/v1/audio/analyses/{id}`,
`GET /api/v1/audio/analyses/{id}/report.pdf`, `GET /api/v1/audio/model`.
`/api/health` reports `media.audio.loaded` and any model error. The encoder
loads on the first request.

From Python (for example a video's soundtrack):

```python
from mediaforensics.audio.analyzer import score_waveform

result = score_waveform(samples, sample_rate)  # (n,) or (n, channels), any rate
result.probability_ai, result.clip.timeline
```

### Reproducing the model

Each heavy step takes the shared `heavy_job_lock` in chunks of at most about
40 minutes and resumes where it stopped.

```powershell
mediaforensics audio data download            # ~4.7 GB, all sources
mediaforensics audio data extract --split train --view train
mediaforensics audio data extract --split val --view clean
mediaforensics audio data extract --split test --view clean
mediaforensics audio data extract --split test --view codec --source asv19 --source mlaad --source peoples
mediaforensics audio ablate                    # layer/pooling ablation, docs/evaluation/audio
mediaforensics audio train --layers <chosen> --pooling <chosen>
mediaforensics audio evaluate                  # metrics.json, README.md and charts
```

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `MF_AUDIO_WEIGHTS_DIR` | bundled `weights/xlsr300m-speech-probe-v1` | Probe weights |
| `MF_AUDIO_MAX_UPLOAD_MB` | 50 | Upload limit |
| `MF_AUDIO_MAX_DURATION_S` | 600 | Longest audio decoded |
| `MF_AUDIO_MAX_WINDOWS` | 150 | Windows scored per file (spread evenly) |
| `MF_AUDIO_RUNTIME` | `auto` (falls back to `MF_RUNTIME`) | `torch`, `openvino` or `auto` |
| `MF_AUDIO_DATA_DIR` | `$MF_DATA_DIR/audio` | Raw data, features, OpenVINO cache |
| `MF_AUDIO_LOAD_MODEL` | `true` | `false` serves file forensics only |
