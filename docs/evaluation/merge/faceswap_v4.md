# Face-swap weights: v3 or v4

Numbers from `faceswap_v4.json` (both models scored on the same rows in Ips-Hsk) and the
verdict gate runs with each version's weights (`gate.json` is the v4 run).

## Question

v3 still failed the verdict gate on YouTube face clips (+4.0 pp). Seven real 1080p clips
scored as face swaps. The cause was a size mismatch: v3 learned from face crops cut from
full-resolution frames, while the video pipeline decodes frames at 1024 px (longest side),
so a small face in a 1080p clip reaches the model blown up from far fewer pixels than it
was trained on. v4 is v3 fine-tuned for 4 epochs on the same data, with two changes:

- every FF++ and outside real crop is cut from frames downscaled to 1024 px, exactly as
  the pipeline decodes them;
- half the training crops, real and fake alike, are shrunk to a random 48-224 px and
  enlarged back (low-resolution faces must not mean "fake").

No gate set was used to train or tune v4. The threshold stays 0.5.

## Result

Video AUC on the same rows:

| Set | v3 | v4 |
|---|---|---|
| FF++ c23 test + held-out outside reals (1024 px crops) | 0.992 | 0.991 |
| Celeb-DF-v1 (unseen) | 0.813 | 0.818 |
| UADFV (unseen) | 0.885 | 0.878 |
| DFDC-Preview (unseen) | 0.857 | 0.848 |

Held-out test split, real faces from YouTube clips (AIGVDBench real, a hold-out of the
training clips) scoring 0.5 or more, by face size:

| Face size | v3 | v4 |
|---|---|---|
| 64-96 px | 19.4% | 10.2% |
| 96-128 px | 12.3% | 2.8% |
| 128-192 px | 1.4% | 0.0% |
| 192 px and more | 0.8% | 0.0% |

The price is recall on fakes: on the same split v4 catches 3-4 points fewer fake crops
at 96 px and above, and 11 points fewer at 64-96 px.

Verdict gate, rise in flagged real files with `MF_FACESWAP_IN_VERDICT` on (limit +1.0 pp):

| Real set | v3 | v4 |
|---|---|---|
| OpenFake real photos (400) | +0.0 | +0.0 |
| Real close-up photos of people (787) | +0.1 | +0.0 |
| Real 1080p validation clips (200) | +0.0 | +0.5 |
| CelebV-HQ real, test (127) | +0.0 | +0.0 |
| YouTube face clips (177) | +4.0 | +0.6 |

Clips whose face-swap score reaches 0.5 on YouTube face clips: 7 with v3, 1 with v4.

## Decision

- **Load v4** (`faceswap-ffpp-r101-v4`, the new default). It is the first version to pass
  the gate on every real set, and it is as good as v3 on FF++.
- **Unseen fakes are about even**: Celeb-DF up 0.005, UADFV down 0.008, DFDC-Preview down
  0.009 video AUC.
- **`MF_FACESWAP_IN_VERDICT` stays off for now.** v4 passes the rule that would allow it,
  but turning the score into the verdict is a separate decision left to the project owner.
