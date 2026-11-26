| Set | n (AI / real) | ROC-AUC | TPR @ 5% FPR | TPR @ threshold | FPR @ threshold |
|---|---|---|---|---|---|
| Validation (seen families) | 440 / 400 | 0.987 | 94.1% | 95.5% | 6.0% |
| Held-out families (test) | 540 / 300 | 0.986 | 94.6% | 91.5% | 2.3% |
| Held-out, social re-encode | 540 / 300 | 0.966 | 84.4% | 94.3% | 12.7% |
| External (Sora 2, Veo 3, NFI portraits) | 287 / 300 | 0.930 | 71.4% | 65.8% | 2.3% |
| Baseline: image probe on held-out | 540 / 300 | 0.884 | 61.9% | 90.9% | 45.7% |

| Generator (held-out / external) | n | AUC vs real | Likely AI | No indicators |
|---|---|---|---|---|
| AccVideo | 60 | 0.989 | 70.0% | 1.7% |
| CausVid | 60 | 0.999 | 100.0% | 0.0% |
| HunyuanVideo | 60 | 0.986 | 58.3% | 1.7% |
| Kling | 60 | 0.974 | 68.3% | 5.0% |
| Luma Dream Machine | 60 | 0.996 | 93.3% | 0.0% |
| OpenAI Sora | 60 | 0.973 | 41.7% | 6.7% |
| Vidu | 60 | 0.987 | 68.3% | 1.7% |
| Wan (hosted) | 60 | 0.990 | 73.3% | 0.0% |
| Wan 2.1 | 60 | 0.981 | 63.3% | 5.0% |
| Google Veo 3 | 80 | 0.941 | 41.2% | 18.8% |
| Kling (portrait) | 20 | 0.926 | 20.0% | 35.0% |
| Luma (portrait) | 21 | 0.993 | 76.2% | 0.0% |
| OpenAI Sora 2 | 80 | 0.872 | 21.2% | 35.0% |
| Pika (portrait) | 20 | 0.949 | 40.0% | 20.0% |
| PixVerse (portrait) | 20 | 0.996 | 95.0% | 0.0% |
| Runway (portrait) | 20 | 0.992 | 80.0% | 0.0% |
| Sora (portrait) | 26 | 0.907 | 15.4% | 38.5% |

| Real clips (resolution controls) | n | Above threshold | Likely AI | No indicators |
|---|---|---|---|---|
| AIGVDBench real test, original 1080p | 300 | 2.3% | 1.7% | 90.0% |
| Same clips re-encoded at 320-720 px | 300 | 8.7% | 1.7% | 83.0% |
| CelebV-HQ real (independent source) | 127 | 37.0% | 13.4% | 45.7% |

| Features | Val AUC | Held-out AUC | External AUC |
|---|---|---|---|
| mean | 0.981 | 0.982 | 0.972 |
| mean+std | 0.987 | 0.986 | 0.930 |
| mean+std+max | 0.987 | 0.986 | 0.938 |
| mean+std+temporal | 0.986 | 0.986 | 0.922 |
| mean+std+max+temporal | 0.986 | 0.986 | 0.931 |
| image probe, frame average (baseline) | 0.818 | 0.884 | 0.779 |

| Seen family, left out of training | n AI (val) | AUC vs real |
|---|---|---|
| AnimateDiff | 20 | 0.998 |
| CogVideoX | 80 | 0.969 |
| EasyAnimate | 40 | 0.910 |
| Jimeng | 20 | 0.997 |
| LTX | 60 | 0.944 |
| Open-Sora | 40 | 0.994 |
| Pika | 20 | 1.000 |
| Pyramid-Flow | 40 | 0.976 |
| Runway | 40 | 0.975 |
| SEINE | 20 | 0.988 |
| SVD | 20 | 1.000 |
| VideoCrafter | 40 | 0.982 |
| _mean | 440 | 0.978 |
