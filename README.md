# MediaForensics

**Detect AI-generated and AI-edited images, and explain why.** MediaForensics
combines two image detectors with file forensics (C2PA Content Credentials,
IPTC/XMP, EXIF, embedded generation parameters):

* a **content detector** that judges whether the scene was invented by an image
  generator (trained on images from 70+ generators), and
* a **pixel-level edit detector** that looks at full-resolution patches and
  catches real photos re-rendered by AI photo editors such as Gemini
  ("Nano Banana") or ChatGPT, even after a screenshot strips the file's
  Content Credentials.

It returns an auditable verdict, heatmaps and a PDF forensic report, through a
web app, a REST API and a CLI. The same command and the same endpoint also take
**videos** and **audio** files: each file is routed by what it contains (see
[One command for any file](#one-command-for-any-file)).

![Web app](docs/assets/screenshot.png)

**Image detector v1.5 (default).** A CLIP probe combined with a fine-tuned Community Forensics
network ([model card](docs/MODEL_CARD.md)):

| Test | v1.4 | v1.5 |
|---|---|---|
| **909-image benchmark** (461 AI, 448 real) | | |
| ROC-AUC | 0.988 | 0.987 |
| AI images scoring 70% or more | 86.1% | **89.6%** |
| &nbsp;&nbsp;FLUX.2 klein images | 74% | **81%** |
| &nbsp;&nbsp;Filtered or heavily recompressed images | 81% | **87%** |
| Real images scoring 70% or more | **1.6%** | 2.5% |
| &nbsp;&nbsp;Real posters | **2.2%** | 8.8% |
| Real images rated "inconclusive" | 8.3% | 8.5% |
| **800 OpenFake test images** (unseen generators) | | |
| ROC-AUC | 0.993 | **1.000** |
| AI images scoring 70% or more | 90.8% | **95.3%** |
| Real images scoring 70% or more | 2.0% | **0.0%** |
| **787 held-out real portraits** scoring 70% or more | 0.6% | **0.4%** |
| **Real phone photos** scoring 70% or more | | |
| &nbsp;&nbsp;2,000 web photos (LAION-Mobile) | 4.0% | **0.8%** |
| &nbsp;&nbsp;1,987 photos by blind users (VizWiz) | 0.8% | **0.2%** |

**Known weakness:** v1.5 wrongly scores about 1 in 11 real posters at 70% or more, mostly flat
graphics, ads and digital illustrations.

The next two sections, **Results** and **AI-edited photos**, were measured with the older v1.1
content detector (the CLIP probe alone). They have not been rerun with v1.5.

<!-- RESULTS:START -->
## Results

| Evaluation set | Images | ROC-AUC | Balanced accuracy | AI caught at 5% FPR | Real images flagged |
|---|---|---|---|---|---|
| OpenFake validation (seen generators, out-of-fold) | 1,562 | 0.993 | 96.4% | 96.6% | 2.0% |
| OpenFake test (unseen generators) | 3,108 | 0.974 | 89.7% | 87.3% | 3.0% |
| &nbsp;&nbsp;Robustness subset, original files | 1,096 | 0.976 | 90.0% | 87.5% | 3.1% |
| &nbsp;&nbsp;Same images, social-media recompression | 1,096 | 0.980 | 91.3% | 90.3% | 3.5% |
| &nbsp;&nbsp;Same images, heavy recompression | 1,096 | 0.978 | 90.6% | 87.9% | 3.3% |
| Reddit (in the wild) | 1,545 | 0.963 | 87.4% | 83.2% | 2.9% |
| Real close-up photos of people (held out) | 787 | - | - | - | 5.7% |
| &nbsp;&nbsp;Same photos, cropped to head and shoulders | 787 | - | - | - | 6.5% |

Probe v1.1.0 on `openai/clip-vit-large-patch14`. The decision threshold (0.64) and bands (0.25 / 0.83) were set on the validation split only. The probe also trains on the validation images, so their row uses out-of-fold scores: each image is scored by a probe that did not see it, the same scores used for calibration. "Unseen generators": none of the test split's 20 generators occurs in training. Some are newer versions of trained families (GPT-image 1 -> 1.5/2, Midjourney 6 -> 7, Wan 2.2 -> 2.5); others are entirely new (Z-Image, Illustrious, Flux.2 Klein, Veo 3, Sora 2, Recraft). Real photos also come from different sources (ImageNet and DOCCI instead of LAION and Pexels). The numbers measure the pixel detector alone: file forensics are switched off, since a C2PA or IPTC declaration settles a case outright whenever it is present. "Real images flagged" is the false-positive rate at the decision threshold. The two close-up rows hold only real photos (held-out Open Images photos whose largest face covers at least 5% of the frame, then the same photos cropped to head and shoulders), so they show how often real close-ups of people are flagged. Full tables: [docs/evaluation/README.md](docs/evaluation/README.md).

<img src="docs/evaluation/roc.png" width="48%" alt="ROC curves"> <img src="docs/evaluation/scores_test.png" width="48%" alt="Score distribution">

<details><summary>Detection rate per generator (test split)</summary>

![Per-generator detection](docs/evaluation/generators_test.png)

</details>
<!-- RESULTS:END -->

<!-- EDIT-RESULTS:START -->
### AI-edited photos

AI photo editors such as Gemini re-render a real photo, so its content still looks
real and the content detector alone misses most edits. The pixel-level edit detector
scores 224 px patches at full resolution. Share of images that get a 'likely AI'
verdict, without any help from file metadata:

| Evaluation set | 'Likely AI', content detector only | 'Likely AI', both detectors | Real photos wrongly 'likely AI' (content only / both) | Real photos 'inconclusive' |
|---|---|---|---|---|
| Gemini edits of real photos (held-out pairs) | 22.8% | 98.7% | 2.5% / 2.8% | 13.1% |
| edits of people only | 30.0% | 99.5% | 3.4% / 3.9% | 14.8% |
| OpenFake validation: LAION/Pexels photos vs fully generated images | 89.2% | 91.5% | 0.4% / 0.4% | 7.0% |
| Outside: ImageNet/DOCCI photos vs 20 newer generators | 74.2% | 75.2% | 1.2% / 1.2% | 7.8% |

For the edit rows, the real photos are the unedited originals of the same pictures.

Held-out Gemini edits flagged by the edit detector: 99.6% of original files, 98.1% after a screenshot, 94.7% after social-media recompression. Full tables: [docs/evaluation/edits/README.md](docs/evaluation/edits/README.md).
<!-- EDIT-RESULTS:END -->

## Features

- **Two independent kinds of evidence.**
  *File forensics* reads what the file declares: signed C2PA manifests (Adobe
  Firefly, OpenAI, Google, camera makers), the IPTC `DigitalSourceType` field,
  Stable Diffusion / ComfyUI / NovelAI / InvokeAI parameters, AI tool names,
  camera EXIF and JPEG quality. The *detector* looks at the pixels.
- **A content detector with two views.** A calibrated linear probe on frozen CLIP
  ViT-L/14 features reads the whole image, and a fine-tuned Community Forensics
  ViT-S/16 reads the central 384 px at native resolution. v1.5 was trained on 72,544
  images: OpenFake, real portraits, museum posters, phone photos and household photos.
  It is tested on generators left out of training (such as Midjourney 7, GPT-image 1.5
  and 2, Z-Image Turbo, Veo 3 and Sora 2) and on real portraits and phone photos.
- **A pixel-level edit detector.** AI photo editors keep the scene of a real
  photo but re-render every pixel, so the content looks real. The same frozen
  CLIP backbone scores 224 px patches cut at the image's own resolution, with a
  probe trained on real photos paired with Gemini edits of the same photos
  (Pico-Banana-400K) plus diverse real photos, processed identically so that
  file format and size cannot be used as a shortcut. A patch map shows which
  regions look AI-rendered.
- **Honest output.** Calibrated probabilities, three decision bands (likely
  AI / inconclusive / no indicators) set on validation data, explicit
  limitations, and fusion weights you can read in [`fusion.py`](src/mediaforensics/fusion.py).
- **Explainability.** Gradient-based relevance heatmaps, an evidence list with
  sources and strengths, and a PDF report with the file's SHA-256.
- **Built to run anywhere.** FastAPI service with OpenAPI docs, a
  dependency-free web UI, a CLI, Docker, and optional OpenVINO acceleration on
  Intel GPUs (more than 3x faster end to end than PyTorch on a laptop CPU).
- **Engineering hygiene.** Strict mypy, ruff, over 300 tests, CI on Python
  3.10-3.12, no pickled models (safetensors + JSON), and upload limits against
  decompression bombs.

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[c2pa,video,audio]"   # add ,openvino for Intel GPU acceleration

mediaforensics serve                # web app on http://127.0.0.1:8000, API docs at /docs
```

The first start downloads the CLIP ViT-L/14 weights (about 1.7 GB) from
Hugging Face. The trained image, video and audio weights ship with the package. For
images only, `pip install -e ".[c2pa]"` is enough; video and audio files need the
`video` and `audio` extras. The first audio file also downloads the XLS-R 300M model.

**CLI**

```bash
mediaforensics analyze photo.jpg                      # table output
mediaforensics analyze photo.jpg --json --explain     # full JSON
mediaforensics analyze *.png --report reports/        # one PDF per image
mediaforensics analyze photo.jpg --no-model           # file forensics only, no download
mediaforensics data samples --per-class 6             # labelled demo images from OpenFake
```

### One command for any file

`mediaforensics analyze` and `POST /api/v1/analyze` accept images, videos and
audio files alike. The type is decided from the file's content (the extension only
breaks a tie), and the result carries a `media_type`. A file that is none of the
three is refused: the CLI reports it and the API answers `415`. Video and audio need
the `video` and `audio` extras from the [quick start](#quick-start); without them the CLI
says which one to install and the API answers `501`.

```bash
mediaforensics analyze photo.jpg clip.mp4 voice.wav       # mixed batch, one table
mediaforensics analyze clip.mp4 --json --report out.pdf   # video JSON + PDF report
curl -F "file=@clip.mp4" http://127.0.0.1:8000/api/v1/analyze
```

The per-media groups (`mediaforensics video ...`, `mediaforensics audio ...`,
`/api/v1/video/...`, `/api/v1/audio/...`) are still there for the media-specific
options and data tools.

**Streamlit (shareable link)**

```bash
pip install -e ".[dev,video,audio]"   # dev includes Streamlit
streamlit run streamlit_app/app.py    # one page, one file at a time
```

The same detectors in a page that fits a free Streamlit Community Cloud app;
see [docs/DEPLOY_STREAMLIT.md](docs/DEPLOY_STREAMLIT.md).

**Docker**

```bash
docker compose up --build          # bakes the CLIP weights into the image
```

The Docker image analyzes images only. It does not install the `video` and `audio` extras.

**REST API**

```bash
curl -F "file=@photo.jpg" "http://127.0.0.1:8000/api/v1/analyze?explain=false"
curl -o report.pdf "http://127.0.0.1:8000/api/v1/analyses/<id>/report.pdf"
```

<details>
<summary>Example response (abridged)</summary>

```json
{
  "verdict": "likely_ai_generated",
  "verdict_label": "Likely AI-generated",
  "score": 0.97,
  "summary": "The detector rates this image 97% likely to be AI-generated. No signed provenance confirms it, ...",
  "model": {"name": "clip-commfor-image-fusion", "probability_ai": 0.97, "band_low": 0.254, "band_high": 0.83, "crops": 1},
  "evidence": [
    {"source": "model", "code": "model.score", "direction": "ai", "strength": "strong", "...": "..."},
    {"source": "file", "code": "file.no_metadata", "direction": "neutral", "strength": "info", "...": "..."}
  ],
  "file": {"filename": "photo.jpg", "sha256": "…", "width": 1024, "height": 1024}
}
```
</details>

## Detectors

| Detector | Input | What it scores | Model | In the verdict? | Details |
|---|---|---|---|---|---|
| Content | image | Whole image generated by AI | CLIP ViT-L/14 probe + Community Forensics ViT-S/16 | yes | [model card](docs/MODEL_CARD.md) |
| Edit | image | Real photo re-rendered by an AI editor | CLIP ViT-L/14 + patch probe | yes | [model card](docs/MODEL_CARD.md) |
| File forensics | any image file | C2PA, IPTC/XMP, EXIF, generation parameters | rules | yes | [architecture](docs/ARCHITECTURE.md) |
| Video | video | Frames, face tracks, timeline | CLIP ViT-L/14 probes + Community Forensics ViT-S/16 | yes | [model card](docs/MODEL_CARD_VIDEO.md) |
| Audio | audio file | Synthetic or cloned speech | frozen XLS-R 300M + linear probe | yes | [model card](docs/MODEL_CARD_AUDIO.md) |
| Face swap | photo faces and video face tracks | Face swapped or re-enacted (FaceForensics++ style) | ResNet-101 on YuNet crops | **no, information only** (`MF_FACESWAP_IN_VERDICT`, off) | [model card](docs/MODEL_CARD_FACESWAP.md) |
| Soundtrack | video with audio | Audio detector run on the video's soundtrack (`soundtrack` in the result) | the audio probe | **no, information only** (`MF_SOUNDTRACK_IN_VERDICT`, off) | [video](docs/VIDEO.md) |

The face-swap and soundtrack scores are in the JSON and the PDF report whether or not
they feed the verdict. Both were tested against the existing real sets
([docs/evaluation/merge/](docs/evaluation/merge/README.md)), with the rule that a score
may enter the verdict only if no real set's share of flagged files rises by more than
1.0 percentage point. The face-swap score (v4) passes, at +0.6 points at most, but stays
off by default until the project owner decides to turn it on. The soundtrack score fails
(+2.4 points on CelebV-HQ) and stays off. An audio model and an edit ResNet from the
author's earlier research prototype (Ips-Hsk, not public) were also tested head-to-head and not adopted; the same page has the numbers.

**Read the face-swap score with care.** On its own it rates 1 of 177 real YouTube face
clips (0.6%) and none of 787 real close-up photos of people as 50% or more likely
swapped. It catches FaceForensics++-style swaps well (video AUC 0.99 on the FF++ test),
but it is weaker on swap methods it was not trained on: video AUC 0.82 on Celeb-DF v1, 0.85
on the DFDC preview and 0.88 on UADFV. Do not treat it as proof either way.

## Configuration

Settings come from environment variables. Weights live in the package by default, except
the face-swap weights, which are not committed (see `MF_FACESWAP_WEIGHTS_DIR` below).

| Variable | Default | Meaning |
|---|---|---|
| `MF_WEIGHTS_DIR` | `weights/clip-commfor-image-v1` | Image content detector (v1.5 fused; set `weights/clip-l14-probe-v1` for v1.1) |
| `MF_EDIT_WEIGHTS_DIR` | `weights/clip-l14-edit-v1` | Edit probe; `MF_EDIT_DETECTOR=0` turns the edit detector off |
| `MF_VIDEO_WEIGHTS_DIR`, `MF_VIDEO_FACE_WEIGHTS_DIR` | `weights/clip-commfor-video-v1`, `weights/clip-l14-face-v1` | Video detector (v1.3 fused; set `weights/clip-l14-video-v1` for v1.1) and face-track probe |
| `MF_AUDIO_WEIGHTS_DIR` | `weights/xlsr300m-speech-probe-v1` | Audio probe |
| `MF_FACESWAP_WEIGHTS_DIR` | `weights/faceswap-ffpp-r101-v4` | Face-swap ResNet-101 (171 MB, **not committed**); without it the face-swap score is skipped and everything else runs. The weights and their export script are not public, because of the FaceForensics++ terms (see the [model card](docs/MODEL_CARD_FACESWAP.md)) |
| `MF_FACESWAP_IN_VERDICT` | `0` | `1` makes the face-swap score `moderate` evidence in the verdict |
| `MF_SOUNDTRACK_IN_VERDICT` | `0` | `1` makes the soundtrack's audio score part of the video verdict |
| `MF_DEVICE`, `MF_RUNTIME`, `MF_NUM_THREADS` | `auto` | Torch device and runtime (`torch` or `openvino`) |
| `MF_MAX_UPLOAD_MB` | 25 images, 200 video (`MF_VIDEO_MAX_UPLOAD_MB`), 50 audio (`MF_AUDIO_MAX_UPLOAD_MB`) | Upload limits |

The face-swap scorer needs the `faceswap` extra: `pip install -e ".[faceswap]"`
(video needs `video`, audio needs `audio`).

## Performance

Image detector v1.5, measured on a laptop (Intel i7-12700H, Iris Xe integrated GPU, no CUDA)
with eight sample images, after the models had loaded. Middle value, with the range in brackets:

| Runtime | Content detector | Edit detector | Full analysis |
|---|---|---|---|
| OpenVINO, Iris Xe GPU, FP16 (`pip install -e ".[openvino]"`) | 0.5 s (0.2-0.5) | 0.6 s (0.5-1.1) | 1.2 s (0.9-1.7) |
| PyTorch, CPU, FP32 (default, Docker) | 1.2 s (0.7-1.5) | 2.9 s (2.1-4.9) | 4.1 s (3.1-6.3) |

Heatmaps add about 4-5 s, because their gradients run in PyTorch. Both runtimes give the same
answer: on ten sample images the content score differed by less than 0.001. File forensics take
a few milliseconds. The CLIP probe and the edit detector share one CLIP backbone.

## How it works

```mermaid
flowchart LR
    U[Image bytes] --> L[Safe decode + SHA-256]
    L --> F[File forensics<br/>C2PA · IPTC/XMP · EXIF · PNG chunks]
    L --> D[Content detector<br/>whole image at 224 px → CLIP → probe<br/>+ central 384 px → Community Forensics]
    L --> E[Edit detector<br/>native-resolution patches → CLIP → probe]
    F --> X[Fusion<br/>documented log-odds weights]
    D --> X
    E --> X
    X --> V[Verdict · score · evidence · heatmaps · PDF]
```

1. **Decode safely.** Size, pixel-count and decompression-bomb limits; the
   SHA-256 of the exact bytes identifies the file in the report.
2. **File forensics.** A signed C2PA claim of `trainedAlgorithmicMedia`,
   an IPTC source-type label or embedded generation parameters settle the
   question on their own. Camera EXIF is weak evidence, because it is easy to
   forge, and missing metadata is not evidence at all.
3. **Content detector.** Two networks read the image and their scores are combined:
   - *CLIP probe.* The image is resized to a 224 px short side and covered with up to
     three square crops. A frozen CLIP ViT-L/14 encodes each crop, and a
     logistic-regression probe scores the CLS tokens of layers 12/16/20/24 plus the
     projected embedding (4,864 features). In an [ablation](docs/evaluation/ablation.md)
     with the v1.1 probe, these multi-layer features beat the final embedding alone (the
     UnivFD recipe) on every evaluation set, e.g. Reddit 0.956 vs 0.931 ROC-AUC.
   - *Community Forensics.* A ViT-S/16, fine-tuned on this project's training images,
     reads the central 384 px at native resolution, where fine generator traces survive.

   A weighted sum of the two logits (`fusion.json`) is calibrated with Platt scaling. The
   content heatmap shows the CLIP probe's view only.
4. **Edit detector.** The image is only capped at 1536 px on its long side, and
   up to 3 x 3 patches of 224 px are cut at that resolution, so the texture an
   AI renderer leaves in every pixel survives. The same CLIP backbone encodes each
   patch; a second probe scores it, and the mean patch logit is calibrated.
   Because AI editors re-render the whole frame, even a small edit (a new hair
   colour, a removed object) leaves the traces everywhere.
5. **Fusion.** File evidence shifts both detectors' log-odds by fixed amounts.
   The content detector decides *likely AI-generated*; if only the edit
   detector is above its upper band the verdict is *likely AI-edited*; if both
   are below their lower bands it is *no AI indicators*; anything else is
   *inconclusive*. Signed or embedded declarations of AI use decide on their own.

Design decisions, references and the full weight table are in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md); training data, metrics and
known failure modes are in the [model card](docs/MODEL_CARD.md).

## Reproduce the models

**v1.5 (default).** This repository holds the v1.5 weights, but not its training scripts, which
are in a separate research repository. The [model card](docs/MODEL_CARD.md) describes the data,
training steps and tests.

**CLIP probe v1.1 and the edit detector.** The commands below rebuild these two. `train` writes to
`weights/clip-l14-probe-v1` and leaves the default v1.5 weights alone; set `MF_WEIGHTS_DIR` to that
folder to use the result.

Training uses [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake)
(CC BY-NC 4.0, about 4M images). Rather than downloading 3 TB, the pipeline
reads random parquet *row groups* over HTTP range requests and caches only
CLIP features.

```bash
pip install -e ".[train,openvino]"
mediaforensics data extract --split validation --rows 1500
mediaforensics data extract --split train --rows 8000 --mode train
mediaforensics data extract --split test --rows 3000 --robust-fraction 0.35
mediaforensics data extract --split reddit --rows 1500
mediaforensics data portraits --photos 4000   # real close-ups of people (Open Images), for evaluation
mediaforensics data portrait-features          # whole photo + head-and-shoulders crop
mediaforensics train                 # writes src/mediaforensics/weights/clip-l14-probe-v1
mediaforensics evaluate              # writes docs/evaluation/ and refreshes the tables here
python scripts/ablation.py           # feature ablation -> docs/evaluation/ablation.md
python scripts/content_breakdown.py --weights <old> --weights <new>  # portraits vs other images

# Edit detector: real photos + Nano-Banana edits, raw OpenFake files, patch features
mediaforensics data edits --pairs 3000
mediaforensics data raw --split train --per-class 2000
mediaforensics data raw --split test --per-class 400
mediaforensics data edit-features    # resumable; native-resolution patches
mediaforensics train-edit            # writes src/mediaforensics/weights/clip-l14-edit-v1
mediaforensics evaluate-edit         # writes docs/evaluation/edits/ and the tables here
```

Extraction is resumable and deterministic (seeded plans are saved next to the
features). On a laptop it is limited by download speed, not compute.

## Project layout

```
src/mediaforensics/
  analyzer.py        orchestration (images)
  routing.py         content-based routing: image, video or audio -> the right analyzer
  plugins.py         mounts the video and audio packages (API routes, CLI groups)
  fusion.py          evidence weights -> verdict
  forensics/         C2PA, XMP/IPTC, EXIF, PNG chunks, JPEG
  detectors/         CLIP backbone (PyTorch/OpenVINO), probe, content + edit detectors
  video/, audio/     media plug-ins (own analyzer, fusion, API router, CLI group, reports)
  faceswap/          ported face-swap scorer (ResNet-101 on YuNet crops)
  report/pdf.py      PDF forensic report
  api/               FastAPI app + static web UI
  data/, training/   OpenFake, Pico-Banana and Open Images sampling, feature caches, training, evaluation
  weights/           trained detector weights (safetensors + JSON config)
tests/               unit, API, CLI and pipeline tests (pytest -m "not slow")
docs/                architecture, model cards, evaluation outputs
docs/evaluation/merge/   head-to-head results from merging the research prototype
```

## Limitations and responsible use

- Scores are statistical. Treat **likely AI** as a lead to investigate, not
  proof, and **no AI indicators** as "nothing found", not "authentic".
- Accuracy drops on generators released after the training data, on heavily
  recompressed or resized images, and on screenshots.
- **Real posters.** v1.5 scores about 1 in 11 real posters (8 of 91) at 70% or more, mostly flat
  graphics, ads and digital illustrations.
- Few ordinary photos are wrongly flagged: 0.4% of 787 real close-ups of people, 0.8% of 2,000
  web phone photos and 0.2% of 1,987 photos by blind users score 70% or more. It can still happen.
- About 1 in 10 AI images on the 909-image benchmark score below 70%.
- The edit detector looks for AI re-rendering of pixels. Phone "beauty" modes
  and AI filters re-render pixels too and can trigger it; small edits pasted
  into an otherwise untouched photo (classic inpainting in Photoshop) may be
  missed.
- The face-swap score is information only by default and is not calibrated
  outside its training data. It rarely flags real faces (0.6% of real YouTube
  face clips, none of 787 real close-ups), but it misses many swaps made with
  methods outside FaceForensics++ (video AUC 0.82 on Celeb-DF v1, 0.85 on the DFDC
  preview). A low score does not mean a face is genuine.
- Do not use the output as the sole basis for decisions about people.

## Roadmap

- A face-swap score that generalises beyond FaceForensics++: train on more swap
  methods and test on a method held out of training (the current v4 already passes
  the real-file gate; see [docs/evaluation/merge/](docs/evaluation/merge/README.md)).
- Audio: wav2vec2/WavLM front end + AASIST (ASVspoof 5, In-the-Wild) as an alternative
  to the current probe.
- Evaluation on Deepfake-Eval-2024 (gated; needs the authors' approval).
- Pixel-accurate masks of edited regions (the patch map is coarse).
- More photo editors in the edit detector's training data (GPT-image, Flux
  Kontext, Qwen-Image-Edit) and real selfies taken with phone beauty modes.
- Real posters, ads and digital illustrations in the content detector's training data, to fix its
  main weakness.

## Credits

- Ojha, Li & Lee, *Towards Universal Fake Image Detectors that Generalize Across Generative Models*, CVPR 2023.
- Koutlis & Papadopoulos, *Leveraging Representations from Intermediate Encoder-blocks for Synthetic Image Detection* (RINE), ECCV 2024.
- Park & Owens, *Community Forensics*, CVPR 2025: `OwensLab/commfor-model-384` (MIT), fine-tuned here for images and video.
- OpenFake dataset, ComplexDataLab (CC BY-NC 4.0). The bundled image weights inherit its non-commercial terms.
- Other v1.5 training photos: Victoria and Albert Museum posters (non-commercial use), Dollar Street (CC BY / BY-SA 4.0) and phone photos linked by LAION-Mobile (list CC BY 4.0; the photos keep their owners' rights). None are redistributed.
- Open Images V7 (Google; photos CC BY 2.0, annotations CC BY 4.0): photos of people with large faces, chosen by their "Human face" boxes. Some train v1.5; 787 held-out ones measure how often real close-ups are flagged. The photos are not redistributed.
- Pico-Banana-400K, Apple (CC BY-NC-ND 4.0), with Open Images photos (CC BY 2.0). Used to train the edit probe for non-commercial research and demonstration; the dataset itself is not redistributed.
- OpenAI CLIP ViT-L/14; C2PA via `c2pa-python`.
- The face-swap scorer is a ResNet-101 fine-tuned on FaceForensics++ in the author's
  research prototype; see [docs/MODEL_CARD_FACESWAP.md](docs/MODEL_CARD_FACESWAP.md) for data and terms.

Code is MIT-licensed; see [LICENSE](LICENSE).
