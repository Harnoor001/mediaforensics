# Model card: faceswap-ffpp-r101 v3 (face-swap scorer, information only)

A ResNet-101 classifier of face crops, fine-tuned end to end on FaceForensics++ videos plus
real faces from outside FF++. It was trained in the Ips-Hsk research repo (run
`runs_gpu/20261211-211517_colab-t4_ffpp_video_hn/runs/ffpp_video16_hn-resnet101`) and is
loaded by `mediaforensics.faceswap.FaceSwapScorer`. Every number below comes from
`docs/evaluation/merge/faceswap_v3.json` (model comparison) and `gate.json` (real-file gate).
v3 replaces v1; the v1 and v2 numbers are kept for comparison.

**Status: information only.** The score shows up as `info` evidence (`model.face_swap`),
as `AnalysisResult.faces[].probability_face_swap` for photos and as
`FaceTrack.probability_face_swap` for video face tracks. It does not change any verdict or
score by default: the verdict gate (`docs/evaluation/merge/gate.md`) passes on four of five
real sets but raises the share of flagged real YouTube face clips by 4.0 percentage points
(limit 1.0), so `MF_FACESWAP_IN_VERDICT` defaults to off. Setting it on makes the score
`moderate` evidence that enters the fusion.

## Summary

| | |
|---|---|
| Question | Is this face swapped or re-enacted (FaceForensics++-style manipulation)? |
| Network | torchvision ResNet-101, `fc` replaced by Dropout(0.3) -> Linear(2048, 1); 44 M parameters, all fine-tuned |
| Input | YuNet face box; a square of side `int(max(w, h) * 1.3)` centred on it, clipped to the frame, resized to 224 px (OpenCV bilinear); RGB / 255, ImageNet mean/std |
| Output | `sigmoid(logit)` = P(fake), uncalibrated; threshold 0.5 |
| Photos | up to 8 faces, largest first, each scored |
| Video | the face tracks already found by the video pipeline (largest first, at most 8; the pipeline keeps 2), up to 8 crops each; track score = mean P(fake) over its crops |
| Training | 4 epochs, batch 32, lr 1e-3, seed 0, balanced sampling, Colab T4 (41 min) |
| Weights | `model.pt` (state dict, 171 MB, loads with `torch.load(..., weights_only=True)`) + `config.json`; **not committed** |

## Installing the weights

The folder is `D:/deepfake-data/mf-weights/faceswap-ffpp-r101-v3/` (`model.pt` +
`config.json`; the sha256 of `model.pt` is in `config.json`). Ips-Hsk's
`scripts/export_faceswap_run.py` writes it from the training run.

Point `MF_FACESWAP_WEIGHTS_DIR` at that folder, or copy it to
`src/mediaforensics/weights/faceswap-ffpp-r101-v3/` (the default; ignored by git). The
scorer also needs the `faceswap` extra (`torchvision`, `opencv-python-headless`). When the
folder or its files are missing the scorer is simply not loaded, every other detector works,
and `/api/health` reports `"face_swap": {"loaded": false, "status": "missing weights"}`.
`--no-model` loads neither YuNet nor this network.

## Training data

All crops are made the way mediaforensics makes them at run time (PyAV decode, the same
YuNet detector, the largest face, the crop above), so training and use see the same input.

* **FaceForensics++ c23 full videos** (Hugging Face `KoreaPeter/faceforensics-c23`): real
  YouTube videos plus Deepfakes, Face2Face, FaceSwap, NeuralTextures and FaceShifter,
  16 frames per video. Split by identity: 200 test identities, among them the 149 that v1
  was tested on, so neither model saw the test faces.
* **Real faces from outside FF++**, added because v2 (FF++ only) called clean photos and
  ordinary video faces fake: Open Images portraits (training split), CelebV-HQ real clips
  (training split) and AIGVDBench real YouTube clips (training split, less a held-out 15%).
  17,688 crops. None of the verdict gate's real sets is used.
* Sampling: half the draws real (even over FF++ real and the three outside sources), half
  fake (even over the five methods).

## Results

Video AUC (mean P(fake) over a video's frames), all three versions scored on the same rows.

| Dataset | Role | v1 | v2 | v3 |
|---|---|---|---|---|
| FF++ c23 test + held-out outside reals | own test | 0.854 | 0.963 | **0.994** |
| Celeb-DF-v1 | unseen | 0.811 | **0.851** | 0.813 |
| UADFV | unseen | 0.841 | **0.980** | 0.885 |
| DFDC-Preview | unseen | 0.815 | **0.858** | 0.857 |

Frame AUC per method on the FF++ test (v1 / v3): Deepfakes 0.901 / 0.988, Face2Face
0.915 / 0.982, FaceSwap 0.878 / 0.984, NeuralTextures 0.775 / 0.952, FaceShifter
0.526 / 0.982. Frame EER 0.276 / 0.071.

Accuracy at 0.5 on held-out real faces (v1 / v2 / v3): Open Images portraits
0.959 / 0.809 / 1.000, CelebV-HQ 0.885 / 0.940 / 0.994, AIGVDBench 0.917 / 0.934 / 0.997,
FF++ real 0.870 / 0.955 / 0.927.

Verdict gate, rise in flagged real files with the score in the verdict (pp; v1 / v2 / v3):
portraits +6.4 / +22.4 / +0.1, 1080p real clips +6.0 / +14.5 / 0.0, CelebV-HQ
+3.1 / +2.4 / 0.0, OpenFake real photos +0.5 / +1.5 / 0.0, YouTube faces
+16.4 / +27.7 / +4.0.

## Known limits

* **Cautious on unseen face-swap sources.** v3 calls 97% of DFDC-Preview real faces real
  but catches only 35-50% of its fakes at 0.5 (Celeb-DF-v1 fakes 61%, UADFV 72%). v2 caught
  more of them but flagged far more real faces. A low score is not evidence that a face is
  real.
* The YouTube face gate still fails at 0.5: 7 of 177 real clips score above it, 1 above 0.8.
  A higher verdict threshold has not been measured against fakes yet.
* Trained on one compression level (c23) of 2019-2020-era methods. Modern face-swap tools,
  heavy recompression, small faces and profile views are untested.
* The score is not calibrated. It shows a ranking, not a probability you can quote.
* No demographic breakdown was measured.

## Licence and terms

Code: MIT (mediaforensics). Weights: **research and non-commercial use only**, because they
derive from the training data:

* **FaceForensics++:** released under its Terms of Use for research and non-commercial use.
  The data must not be redistributed. The weights are not committed and are never shipped
  with the dataset.
* **CelebV-HQ:** non-commercial research use only. **AIGVDBench** (CC BY 4.0) and **Open
  Images** portraits: training reals.
* **Celeb-DF (v1):** research and non-commercial use only, under its own terms. Used here
  for evaluation only. UADFV and DFDC-Preview (Meta DFDC terms): evaluation only.

A commercial product needs a model trained on data licensed for that use.
