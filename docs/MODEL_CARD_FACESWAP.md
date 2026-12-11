# Model card: faceswap-ffpp-r101 v1 (face-swap scorer, information only)

A ResNet-101 classifier of face crops, fine-tuned end to end on FaceForensics++. It was
trained in the Ips-Hsk research repo (run
`runs_gpu/20261209-161520_colab-t4_r101/runs/ffpp_large-resnet101`) and ported to
`mediaforensics.faceswap.FaceSwapScorer`. Every number below comes from
`docs/evaluation/merge/faceswap.json` / `faceswap.md` (Task 4 crop check) and the run's
`results.json`.

**Status: information only.** The score shows up as `info` evidence (`model.face_swap`),
as `AnalysisResult.faces[].probability_face_swap` for photos and as
`FaceTrack.probability_face_swap` for video face tracks. It does not change any verdict or
score by default: the verdict gate (`docs/evaluation/merge/gate.md`) found it raises the
share of real files flagged by more than 1 percentage point, so `MF_FACESWAP_IN_VERDICT`
defaults to off. Setting it on makes the score `moderate` evidence that enters the fusion.

## Summary

| | |
|---|---|
| Question | Is this face swapped or re-enacted (FaceForensics++-style manipulation)? |
| Network | torchvision ResNet-101, `fc` replaced by Dropout(0.3) -> Linear(2048, 1); 44 M parameters, all fine-tuned |
| Input | YuNet face box; a square of side `int(max(w, h) * 1.3)` centred on it, clipped to the frame, resized to 224 px (OpenCV bilinear); RGB / 255, ImageNet mean/std |
| Output | `sigmoid(logit)` = P(fake), uncalibrated; threshold 0.5 |
| Photos | up to 8 faces, largest first, each scored |
| Video | the face tracks already found by the video pipeline (largest first, at most 8; the pipeline keeps 2), up to 8 crops each; track score = mean P(fake) over its crops |
| Training | 5 epochs, batch 32, lr 1e-3, seed 0, Colab T4 (4.4 min) |
| Weights | `model.pt` (state dict, 171 MB, loads with `torch.load(..., weights_only=True)`) + `config.json`; **not committed** |

## Installing the weights

The export writes the folder `D:/deepfake-data/mf-weights/faceswap-ffpp-r101-v1/`:

```bash
python Ips-Hsk/scripts/export_to_mediaforensics.py --what faceswap   # writes model.pt + config.json
```

Point `MF_FACESWAP_WEIGHTS_DIR` at that folder, or copy it to
`src/mediaforensics/weights/faceswap-ffpp-r101-v1/` (the default; ignored by git). The
scorer also needs the `faceswap` extra (`torchvision`, `opencv-python-headless`). When the
folder or its files are missing the scorer is simply not loaded, every other detector works,
and `/api/health` reports `"face_swap": {"loaded": false, "status": "missing weights"}`.
`--no-model` loads neither YuNet nor this network.

## Training data

FaceForensics++ c23 (real YouTube videos plus Deepfakes, Face2Face, FaceSwap and
NeuralTextures), as DeepfakeBench's pre-made 256 px face crops resized to 224, from the
Hugging Face mirror `Ella4839/DeepfakeBench`. Ips-Hsk's `ffpp_large` set: 1,000 videos x 8
frames, split 80/20 by video (test: 243 videos, 1,944 frames). 10% of the training videos
picked the epoch.

## Results

Video AUC (mean P(fake) over a video's frames). "Native" = DeepfakeBench crops, from
`results.json`; "YuNet" = faces found and cropped the mediaforensics way (Task 4).

| Dataset | Role | Native | YuNet | Videos |
|---|---|---|---|---|
| FF++ c23 | own test 20% | 0.862 | 0.876 | 243 |
| Celeb-DF-v1 | unseen | 0.758 | 0.760 (stand-in) | 1,168 |
| UADFV | unseen | 0.841 | - | 98 |
| DFDC-Preview | unseen | 0.815 | 0.821 (stand-in) | 400 (399 with a face) |

Mean native AUC on unseen sets: 0.805. The FF++ YuNet check is the real test (raw FF++ videos
decoded by the mediaforensics pipeline, 8 frames each); the Celeb-DF-v1 and DFDC-Preview
YuNet figures re-crop stored face crops and do not decide.

Accuracy at 0.5 on the FF++ test videos: 0.716 overall; real 0.876, Deepfakes 0.611,
Face2Face 0.689, FaceSwap 0.650, NeuralTextures 0.400. On unseen sets the fake recall at 0.5
is low (Celeb-DF-v1 0.459, UADFV 0.477, DFDC-Preview 0.477 / 0.432), while real faces stay at
0.81-0.89.

## Known limits

* **Weak on unseen face-swap sources.** Video AUC falls from 0.86 on FF++ to 0.76 on
  Celeb-DF-v1. At the 0.5 threshold it misses about half of the fakes from sources it was not
  trained on. A low score is not evidence that a face is real.
* Trained on one compression level (c23) of 2019-era methods. Modern face-swap tools,
  heavy recompression, small faces and profile views are untested.
* The score is not calibrated. It shows a ranking, not a probability you can quote.
* For photos the model sees one frame, so there is no averaging over a track. Its frame AUC
  on FF++ is 0.841, against 0.862 per video.
* No demographic breakdown was measured.

## Licence and terms

Code: MIT (mediaforensics). Weights: **research and non-commercial use only**, because they
derive from the training data:

* **FaceForensics++:** released under its Terms of Use for research and non-commercial use.
  The data must not be redistributed. The weights are not committed and are never shipped
  with the dataset.
* **Celeb-DF (v1):** research and non-commercial use only, under its own terms. Used here
  for evaluation only.
* UADFV and DFDC-Preview (Meta DFDC terms): evaluation only.

A commercial product needs a model trained on data licensed for that use.
