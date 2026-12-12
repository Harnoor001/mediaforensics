# Face-swap weights: v1, v2 or v3

Numbers from `faceswap_v3.json` (the three models scored on the same rows in Ips-Hsk) and
the verdict gate runs with each version's weights.

## Question

Which face-swap weights should mediaforensics load? v1 was trained on DeepfakeBench's FF++
crops (`ffpp_large`, no FaceShifter). v2 was trained on the full FF++ c23 videos, cropped
the mediaforensics way, all six classes. v3 is v2's data plus 17,688 real faces from outside
FF++ (Open Images portraits, CelebV-HQ and AIGVDBench real clips, training splits only).

## Result

Video AUC on the same rows:

| Set | v1 | v2 | v3 |
|---|---|---|---|
| FF++ c23 test + held-out outside reals | 0.854 | 0.963 | 0.994 |
| Celeb-DF-v1 (unseen) | 0.811 | 0.851 | 0.813 |
| UADFV (unseen) | 0.841 | 0.980 | 0.885 |
| DFDC-Preview (unseen) | 0.815 | 0.858 | 0.857 |

Verdict gate, rise in flagged real files with `MF_FACESWAP_IN_VERDICT` on (limit +1.0 pp):

| Real set | v1 | v2 | v3 |
|---|---|---|---|
| OpenFake real photos (400) | +0.5 | +1.5 | +0.0 |
| Real close-up photos of people (787) | +6.4 | +22.4 | +0.1 |
| Real 1080p validation clips (200) | +6.0 | +14.5 | +0.0 |
| CelebV-HQ real, test (127) | +3.1 | +2.4 | +0.0 |
| YouTube face clips (177) | +16.4 | +27.7 | +4.0 |

## Decision

- **Load v3** (`faceswap-ffpp-r101-v3`, the new default). It ranks FF++ fakes best
  (FaceShifter frame AUC 0.982 against 0.526 for v1) and flags the fewest real faces on
  every gate set.
- **v2 is not used**: it generalises best to unseen fake sources but flags up to 27.7 pp
  more real files, confidently (5.8% of real portraits score 0.98 or more).
- **`MF_FACESWAP_IN_VERDICT` stays off**: v3 still fails the gate on YouTube face clips
  (+4.0 pp).
