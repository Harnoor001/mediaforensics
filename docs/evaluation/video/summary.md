| Set | n (AI / real) | ROC-AUC | TPR @ 5% FPR | TPR @ threshold | FPR @ threshold |
|---|---|---|---|---|---|
| Validation (seen families) | 440 / 200 | 0.994 | 97.0% | 96.1% | 3.5% |
| Held-out families (test) | 540 / 300 | 0.985 | 95.0% | 88.0% | 2.7% |
| Held-out, social re-encode | 540 / 300 | 0.961 | 82.0% | 96.9% | 21.0% |
| External (Sora 2, Veo 3, NFI portraits) | 287 / 300 | 0.967 | 85.7% | 76.7% | 2.7% |
| Baseline: image probe on held-out | 540 / 300 | 0.884 | 61.9% | 90.9% | 45.7% |

| Generator (held-out / external) | n | AUC vs real | Likely AI | No indicators |
|---|---|---|---|---|
| AccVideo | 60 | 0.983 | 76.7% | 6.7% |
| CausVid | 60 | 1.000 | 100.0% | 0.0% |
| HunyuanVideo | 60 | 0.980 | 73.3% | 8.3% |
| Kling | 60 | 0.984 | 86.7% | 8.3% |
| Luma Dream Machine | 60 | 0.999 | 100.0% | 0.0% |
| OpenAI Sora | 60 | 0.969 | 76.7% | 10.0% |
| Vidu | 60 | 0.986 | 78.3% | 3.3% |
| Wan (hosted) | 60 | 0.982 | 78.3% | 11.7% |
| Wan 2.1 | 60 | 0.981 | 81.7% | 6.7% |
| Google Veo 3 | 80 | 0.974 | 76.2% | 15.0% |
| Kling (portrait) | 20 | 0.962 | 40.0% | 25.0% |
| Luma (portrait) | 21 | 0.998 | 100.0% | 0.0% |
| OpenAI Sora 2 | 80 | 0.956 | 61.3% | 17.5% |
| Pika (portrait) | 20 | 0.975 | 70.0% | 10.0% |
| PixVerse (portrait) | 20 | 0.999 | 100.0% | 0.0% |
| Runway (portrait) | 20 | 0.991 | 90.0% | 5.0% |
| Sora (portrait) | 26 | 0.912 | 34.6% | 38.5% |

| Real clips (resolution controls) | n | Above threshold | Likely AI | No indicators |
|---|---|---|---|---|
| AIGVDBench real test, original 1080p | 300 | 2.7% | 1.7% | 95.3% |
| Same clips re-encoded at 320-720 px | 300 | 20.0% | 16.0% | 70.7% |

| Features | Val AUC | Held-out AUC | External AUC |
|---|---|---|---|
| mean | 0.994 | 0.985 | 0.967 |
| mean+std | 0.995 | 0.987 | 0.923 |
| mean+std+max | 0.995 | 0.987 | 0.931 |
| mean+std+temporal | 0.994 | 0.988 | 0.915 |
| mean+std+max+temporal | 0.994 | 0.988 | 0.923 |
| image probe, frame average (baseline) | 0.776 | 0.884 | 0.779 |

| Seen family, left out of training | n AI (val) | AUC vs real |
|---|---|---|
| AnimateDiff | 20 | 0.997 |
| CogVideoX | 80 | 0.977 |
| EasyAnimate | 40 | 0.955 |
| Jimeng | 20 | 0.999 |
| LTX | 60 | 0.974 |
| Open-Sora | 40 | 0.997 |
| Pika | 20 | 0.998 |
| Pyramid-Flow | 40 | 0.989 |
| Runway | 40 | 0.993 |
| SEINE | 20 | 0.996 |
| SVD | 20 | 1.000 |
| VideoCrafter | 40 | 0.985 |
| _mean | 440 | 0.988 |
