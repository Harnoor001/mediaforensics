# Model card: faceswap-ffpp-r101 v4 (face-swap scorer, information only)

A ResNet-101 classifier of face crops, fine-tuned end to end on FaceForensics++ videos plus
real faces from outside FF++. It was trained in the Ips-Hsk research repo (run
`runs_gpu/20261212-220142_colab-t4_ffpp_video_v4/runs/ffpp_video16_p1024_hn-resnet101`) and is
loaded by `mediaforensics.faceswap.FaceSwapScorer`. Every number below comes from
`docs/evaluation/merge/faceswap_v4.json` (v3 against v4), `faceswap_v3.json` (v1, v2, v3)
and `gate.json` (real-file gate, v4). v4 replaces v3, which replaced v1; the older numbers
are kept for comparison.

**Status: information only.** The score shows up as `info` evidence (`model.face_swap`),
as `AnalysisResult.faces[].probability_face_swap` for photos and as
`FaceTrack.probability_face_swap` for video face tracks. It does not change any verdict or
score by default. v4 is the first version to pass the verdict gate
(`docs/evaluation/merge/gate.md`) on every real set: the largest rise in flagged real files
is +0.6 percentage points, on YouTube face clips (limit 1.0). `MF_FACESWAP_IN_VERDICT` still
defaults to off until the project owner decides to turn it on. Setting it on makes the score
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
| Training | v3's weights fine-tuned 4 more epochs, batch 32, lr 1e-3, seed 0, balanced sampling, random down-then-up resizing (p 0.5), Colab T4 (42 min) |
| Weights | `model.pt` (state dict, 171 MB, loads with `torch.load(..., weights_only=True)`) + `config.json`; **not committed** |

## Installing the weights

The folder is `D:/deepfake-data/mf-weights/faceswap-ffpp-r101-v4/` (`model.pt` +
`config.json`; the sha256 of `model.pt` is in `config.json`). Ips-Hsk's
`scripts/export_faceswap_run.py` writes it from the training run.

Point `MF_FACESWAP_WEIGHTS_DIR` at that folder, or copy it to
`src/mediaforensics/weights/faceswap-ffpp-r101-v4/` (the default; ignored by git). The
scorer also needs the `faceswap` extra (`torchvision`, `opencv-python-headless`). When the
folder or its files are missing the scorer is simply not loaded, every other detector works,
and `/api/health` reports `"face_swap": {"loaded": false, "status": "missing weights"}`.
`--no-model` loads neither YuNet nor this network.

## Training data

All crops are made the way mediaforensics makes them at run time (PyAV decode, frames
downscaled to 1024 px on the longest side as the video pipeline decodes them, the same YuNet
detector, the largest face, the crop above), so training and use see the same input. v3 cut
its crops from full-resolution frames; in 1080p clips a small face then reached the model
from far more pixels than the pipeline gives it, and real YouTube faces were called fake.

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
* Augmentation: besides flips, colour jitter, blur and JPEG, half the crops of every class
  are shrunk to a random 48-224 px and enlarged back, so a low-resolution face is not a
  sign of a fake.

## Results

Video AUC (mean P(fake) over a video's frames), scored on the same rows. v1, v2 and v3 on
the full-resolution crops (`faceswap_v3.json`); v3 and v4 on the 1024 px crops
(`faceswap_v4.json`).

| Dataset | Role | v1 | v2 | v3 | v3 (1024 px) | v4 (1024 px) |
|---|---|---|---|---|---|---|
| FF++ c23 test + held-out outside reals | own test | 0.854 | 0.963 | 0.994 | 0.992 | 0.991 |
| Celeb-DF-v1 | unseen | 0.811 | 0.851 | 0.813 | 0.813 | 0.818 |
| UADFV | unseen | 0.841 | 0.980 | 0.885 | 0.885 | 0.878 |
| DFDC-Preview | unseen | 0.815 | 0.858 | 0.857 | 0.857 | 0.848 |

Frame AUC per method on the FF++ test, 1024 px crops (v3 / v4): Deepfakes 0.985 / 0.984,
Face2Face 0.978 / 0.975, FaceSwap 0.978 / 0.977, NeuralTextures 0.950 / 0.941,
FaceShifter 0.980 / 0.981. Frame EER 0.077 / 0.080.

Accuracy at 0.5 on held-out real faces, 1024 px crops (v3 / v4): Open Images portraits
1.000 / 1.000, CelebV-HQ 0.995 / 0.996, AIGVDBench (YouTube) 0.955 / 0.984, FF++ real
0.898 / 0.925. Real YouTube faces of 96-128 px scoring 0.5 or more: 12.3% / 2.8%.

Verdict gate, rise in flagged real files with the score in the verdict (pp; v1 / v2 / v3 /
v4): portraits +6.4 / +22.4 / +0.1 / 0.0, 1080p real clips +6.0 / +14.5 / 0.0 / +0.5,
CelebV-HQ +3.1 / +2.4 / 0.0 / 0.0, OpenFake real photos +0.5 / +1.5 / 0.0 / 0.0, YouTube
faces +16.4 / +27.7 / +4.0 / +0.6.

## Known limits

* **Cautious on unseen face-swap sources.** v4 calls 96% of DFDC-Preview real faces real
  but catches only 35-48% of its fakes at 0.5 (Celeb-DF-v1 fakes 44%, UADFV 67%; v3 caught
  61% and 72%). v2 caught more of them but flagged far more real faces. A low score is not
  evidence that a face is real.
* **Fewer real faces flagged costs some fakes.** On the FF++ test v4 catches 3-4 points
  fewer fake crops than v3 at 96 px and above, and 11 points fewer at 64-96 px.
* 1 of 177 real YouTube face clips still scores above 0.5 (v3: 7).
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
