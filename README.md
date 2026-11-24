# mediaforensics

> Working name. Rename the package freely before release.

Detects AI-generated and manipulated media. Like commercial forensic platforms, it works in
layers: file forensics and provenance checks first, then a learned detector, then a fusion step
that gives one verdict and lists the evidence behind it.

## Status

| Layer | State |
|---|---|
| Image: metadata and provenance (C2PA, IPTC DigitalSourceType, generator metadata, EXIF, JPEG tables) | Working, tested |
| Image: frozen CLIP ViT-L/14 + calibrated linear head | Code working and tested; needs a dataset and a trained head |
| Fusion, JSON report, CLI, HTTP API, licence gate | Working, tested |
| PDF forensic report | Planned |
| Audio: wav2vec2/WavLM front end + AASIST | Planned |
| Video: face crops, frame classifier, temporal model | Planned |

## Verdicts

| Verdict | Meaning |
|---|---|
| `declared_ai_generated` | The file itself says it was made with AI (C2PA, IPTC, generator metadata). |
| `likely_ai_generated` | The model score is at or above the AI threshold. |
| `inconclusive` | The score falls between the thresholds, or there is no model and no declaration. |
| `no_ai_indicators` | The score is at or below the real threshold. This does **not** prove the file is authentic. |

The thresholds come from the trained head. They are chosen on validation data so that at most 1%
of real images are called `likely_ai_generated` and at most 5% of AI images are called
`no_ai_indicators`. Every report includes the evidence list, the model version, the thresholds,
a SHA-256 of the file and the known limitations.

## Quick start (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"     # core + test tools
pip install -e ".[ml]"      # torch + transformers, for the image model
pytest
mediaforensics analyze path\to\image.jpg
mediaforensics serve        # http://127.0.0.1:8000/docs
```

Without a trained head, `analyze` still runs the metadata and provenance checks. It reports
`inconclusive` unless the file declares itself AI-generated.

## Training the image detector

1. **Write a manifest**: a CSV with columns `path,label,dataset,split,generator`. Paths can be
   relative to the CSV. `label` is `real` or `fake`. Every `dataset` must be listed in
   `configs/datasets.yaml`.
2. **Extract features once.** Use a GPU (Kaggle and Colab work); CPU is fine for a few thousand
   images. The CLIP weights (~1.7 GB) download from Hugging Face on first use.
   ```powershell
   mediaforensics extract-features data\manifest.csv --split train --out features\train.npz
   mediaforensics extract-features data\manifest.csv --split val   --out features\val.npz
   mediaforensics extract-features data\manifest.csv --split test  --out features\test.npz
   mediaforensics extract-features data\manifest.csv --split test  --out features\test_social.npz --perturb social
   ```
3. **Train**: fits the head, picks the regularisation strength, calibrates and sets thresholds.
   ```powershell
   mediaforensics train --train features\train.npz --val features\val.npz --policy research
   ```
4. **Evaluate on held-out data**, never on validation:
   ```powershell
   mediaforensics evaluate features\test.npz features\test_social.npz
   ```
   This writes JSON and Markdown reports to `reports\eval\`, broken down by generator, with
   generators the head never saw in training marked `(unseen)`.

## Evaluation protocol

A high score on a benchmark proves little. These tests show whether the detector actually works:

- **Unseen generators:** keep at least one generator family out of training entirely and report it separately.
- **Cross-dataset:** train on one source and test on another.
- **Robustness:** re-test with `--perturb jpeg:75`, `resize:0.5` and `social`, which stands in for
  the recompression messaging and social apps apply.
- **Real-world:** report results on Deepfake-Eval-2024 (real deepfakes from social media).

## Data licensing

Many deepfake datasets (FaceForensics++, Celeb-DF, DFDC, GenImage and others) allow
**non-commercial research only**. The code enforces this:

- `configs/datasets.yaml` records each dataset's terms: `commercial_use: true | false | unknown`.
- `--policy research` allows any registered dataset but records warnings in the trained head.
- `--policy commercial` refuses training if any dataset, or any generator used for
  self-generated fakes, is not marked `true`.
- With `MF_LICENSE_POLICY=commercial`, the service refuses to load a head that was trained under
  the research policy.

A commercially clean dataset needs two halves. For real images, use licensed sources such as
Open Images (CC BY; keep the per-image attribution). For fakes, generate your own with models whose
licences allow it (FLUX.1 schnell, SDXL, SD 3.5 under its revenue limit), prompted with captions of
the real images so the content matches. The registry is a record, not legal advice: re-check the
terms before you sell anything.

## HTTP API

| Method | Path | Notes |
|---|---|---|
| `GET` | `/health` | Version, licence policy, detector status |
| `POST` | `/v1/analyze/image` | Multipart field `file`; returns the full report |

Set `MF_API_KEYS=key1,key2` to require an `X-API-Key` header. Uploads are analysed in memory and
never stored. In production, also cap the upload size at the reverse proxy.

## Configuration

All settings are environment variables with the prefix `MF_`, or entries in `.env`. See
[.env.example](.env.example).

## Layout

```
configs/datasets.yaml        licence registry
src/mediaforensics/
  forensics/                 metadata, provenance, C2PA (no ML)
  detectors/                 CLIP embedder, linear head, image detector
  training/                  manifests, features, training, metrics, evaluation, perturbations
  fusion.py                  evidence -> verdict
  pipeline.py                one image -> AnalysisReport
  api/app.py                 FastAPI service
  cli.py                     command line
tests/
```

## Limitations and responsible use

- Scores are probabilities, not proof. Use human review for consequential decisions.
- Detectors degrade on generators released after training. Retrain regularly on fresh fakes.
- Metadata can be stripped or forged; its absence is not evidence either way.
- Out of scope: child sexual abuse material and non-consensual intimate imagery. That work needs
  law-enforcement partnerships and data that cannot legally be collected.
- Face and voice data count as biometric personal data under GDPR and India's DPDP Act. Plan for
  consent, retention limits and deletion before adding the video and audio layers.
