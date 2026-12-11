# Merging the Ips-Hsk prototype: head-to-head results

The Ips-Hsk research prototype trained its own audio, face-swap and edit models. Before
any of them entered this package, each was scored against what mediaforensics already
had, on data neither side trained on. This folder holds those comparisons. Every number
in the pages below is generated from the JSON next to it; do not edit them by hand.

| Task | Question | Report | Data | Decision |
|---|---|---|---|---|
| 2 | Audio: is the Ips-Hsk wav2vec2 audio v6 (or a combined score) better than the XLS-R probe? | [audio.md](audio.md) | [audio.json](audio.json) | **`keep_probe`.** The probe wins on 4 of 5 sets; the combined score does not beat both models on Modern TTS (combined 0.973, probe 0.985, v6 0.923). Nothing was ported. |
| 3 | Port the audio score. | - | - | **Skipped**, because Task 2 kept the probe. |
| 4 | Face swap: do the Ips-Hsk ResNet-101 models keep their AUC on YuNet crops, and which one? | [faceswap.md](faceswap.md) | [faceswap.json](faceswap.json) | **Port `ffpp_large-resnet101`.** On the FF++ test videos it scores 0.876 with YuNet crops against 0.862 native (bar 0.832). Ported in Task 7. |
| 8 | Edit: is the Ips-Hsk MagicBrush ResNet-101 better than the image pipeline? | [edit.md](edit.md) | [edit.json](edit.json) | **Not ported.** It wins on 1 of 4 sets (MagicBrush); the rule needs 2. |
| 9 | Should the face-swap score or the video soundtrack score feed the verdict? | [gate.md](gate.md) | [gate.json](gate.json) | **No, both default off.** Face swap raises real-file flags by up to +16.4 percentage points; the soundtrack by up to +2.4. The rule allows +1.0. |

Tasks 1, 5, 6 and 7 (setup, the soundtrack score in video results, routing, and the
face-swap port) have no head-to-head, so they have no page here.

## What each decision means for the code

- **Audio.** The audio detector is still the frozen XLS-R 300M + logistic probe
  (`xlsr300m-speech-probe-v1`). The Ips-Hsk audio v6 is not in this package. Tested
  against it on 4 sets with fakes: probe AUC 0.964 / 0.985 / 0.999 / 0.911 against v6
  0.907 / 0.923 / 0.982 / 0.879 (In-the-Wild, Modern TTS, Fake-or-Real, ASVspoof 2019 LA
  eval; decision half). Only clips neither model trained on count.
- **Face swap.** `src/mediaforensics/faceswap/` scores YuNet face crops with the
  FF++-trained ResNet-101. The score is shown, not fused (see below). Model card:
  [MODEL_CARD_FACESWAP.md](../../MODEL_CARD_FACESWAP.md). Weights are not committed:
  `Ips-Hsk/scripts/export_to_mediaforensics.py --what faceswap` writes them to
  `D:/deepfake-data/mf-weights/faceswap-ffpp-r101-v1/`, and `MF_FACESWAP_WEIGHTS_DIR`
  points at that folder.
- **Edit.** The image pipeline keeps its own edit detector (CLIP probe on native-resolution
  patches). Ips-Hsk's ResNet-101 reaches AUC 0.986 on MagicBrush against 0.795 for the
  pipeline, but loses on CocoGlide (0.615 against 0.664), OpenSDI SD1.5 (0.779 against
  0.982) and OpenSDI Flux.1 (0.765 against 0.956). So there is no edit-ResNet setting
  and no `MF_EDIT_RESNET_*` variable.
- **Verdict gate.** Two switches, both off by default: `MF_FACESWAP_IN_VERDICT` and
  `MF_SOUNDTRACK_IN_VERDICT`. Off, the score is `info` evidence: visible in the JSON and
  the PDF, no effect on the verdict. On, it is `moderate` evidence that enters the fusion.
  There is no edit switch (nothing was ported) and no audio gate (nothing new to gate).

## Read the face-swap score with care

On its own the face-swap detector rates a large share of **real** faces at or above its
0.5 threshold ("50% likely swapped"). On the real files of the gate evaluation
([gate.md](gate.md)):

| Real files | Face-swap score at or above 0.5 |
|---|---|
| YouTube face clips (AIGVDBench real, with a tracked face) | 30 of 177 (16.9%, about 17%) |
| Real close-up photos of people (Open Images, held out) | 52 of 787 (6.6%, about 7%) |

The score is uncalibrated outside FaceForensics++, where it was trained. Do not read it
as proof that a face was swapped, even as information; that is also why it does not feed
the verdict by default.

## Limits of the gate

- The OpenFake Reddit real photos could not be gated: only their CLIP features were
  cached, the image files were never saved. The face-swap switch was left off on the sets
  that were scored, which already break the rule.
- The soundtrack switch was in effect tested on one set. Of the three real video sets,
  only CelebV-HQ has soundtracks (127 of 127 scored). The AIGVDBench validation clips and
  the YouTube face clips have no audio track, so they show +0.0 pp trivially. On CelebV-HQ
  the soundtrack score raised real flags from 13.4% to 15.7% (+2.4 pp), which fails the rule.
- Off and on are the same files with the same detector outputs: the on verdict re-runs the
  fusion with the score as a gated input. A live re-analysis of 5 files per set with both
  switches on matched the re-fused verdict every time.

## Reproducing

The comparison scripts are in `scripts/compare/` (`audio.py`, `faceswap.py`, `edit.py`,
`verdict_gate.py`). They read evaluation data from `D:/deepfake-data` and the Ips-Hsk run
folders, so they need those on disk; the generated reports here are the record.
