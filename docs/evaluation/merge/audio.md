# Audio head-to-head: XLS-R probe vs Ips-Hsk audio v6

Decision: **`keep_probe`**

- **Probe:** frozen XLS-R 300M + logistic probe (`xlsr300m-speech-probe-v1`), scored here through `AudioAnalyzer.score_samples` (runtime openvino-gpu-f16).
- **v6:** Ips-Hsk audio v6, a fine-tuned wav2vec2-base; per-clip scores taken from its scores CSV (`audio-wav2vec2-ft-mlaad-real`), not re-run.
- **Combined:** the mean of the probe's calibrated log-odds and v6's `logit(score)`; nothing fitted. Its threshold for false alarms is the mean of the two thresholds' log-odds (probability 0.424); the brief defines none, and it is used only for the false-alarm figures (the real speech mix), not in the AUC rule.
- **Clips:** the Ips-Hsk prepared clips (16 kHz, silence-trimmed, 6 s); both models see the same samples. Script: `scripts/compare/audio.py`.

## Exclusions

Only clips neither model trained on are compared. Sets dropped whole: `asvspoof_train`, `asvspoof5`, `mlaad` (both models trained on them).

| Set | Clips | Excluded (brief rules) | Excluded (probe saw the clip) | Kept (real / fake) | Decision / report half |
|---|---|---|---|---|---|
| In-the-Wild | 5878 | 0 | 0 | 5878 (2939 / 2939) | 2976 / 2902 |
| Modern TTS | 1866 | Kokoro (probe trained on it): 68 | 0 | 1798 (933 / 865) | 900 / 898 |
| Fake-or-Real (norm) | 1860 | 0 | 0 | 1860 (930 / 930) | 930 / 930 |
| ASVspoof 2019 LA eval | 1712 | asv19 system trained on by probe: 716 | probe training clip: 87; probe validation clip: 10 | 899 (762 / 137) | 465 / 434 |
| Real speech mix (test) | 2893 | realmix train split (v6 trained on it): 2285 | 0 | 608 (608 / 0) | 304 / 304 |

- **ASVspoof 2019 systems.** The probe's `config.json` lists spoof systems A07, A08, A09, A11, A12, A14, A15, A16, A17, A18, A19, A20, A21, A22 under `training.train_systems`; with v6's A01-A06 these fakes are excluded. Kept fake systems: A10 (80), A13 (57).
- **Disagreement with the model card.** `docs/MODEL_CARD_AUDIO.md` reports ASVspoof 2019 A10 and A17-A19 as held out. The config is the authority here, so A17-A19 are excluded. The config merges ASVspoof 2019 and ASVspoof 5 attack names in one list, and its counts show the A17-A22 entries are ASVspoof 5 attacks: A07-A09, A11, A12, A14-A16 add up to `asv19:spoof` = 799 and A17-A22 to `asv5:spoof` = 441. So excluding ASVspoof 2019 A17 and A18 is conservative (the probe never trained on them); A19 is the same algorithm as A06, which v6 trained on, so it would be excluded anyway. The fake side of this set is therefore A10 and A13 only.
- **Clips the probe saw (beyond the brief).** The asvspoof_eval rows were mapped back to ASVspoof utterance IDs (rebuilding Ips-Hsk's seeded sampling; every waveform matched bit for bit) and compared with the probe's own training and validation clips (its feature cache). The probe trained on part of the same ASVspoof 2019 eval shard, so those exact clips are dropped from the primary analysis. The realmix test People's Speech recordings were checked the same way.
- **Modern TTS:** Kokoro (file prefix `hg`) dropped; the probe trained on MLAAD's Kokoro.
- **Real speech mix:** only the `test` split (v6 trained on the rest); it is real-only, so it is compared on false alarms, not AUC. Its People's Speech part comes from recordings the probe never trained on, but the probe did train on other People's Speech recordings (and v6 on other realmix recordings).
- **LibriSpeech and People's Speech as their own real-only sets:** absent. They are not in the prepared clip sets and v6 has no scores for them (and the probe trained on both corpora).

## Results: decision half

| Set | Real / fake | Probe AUC | v6 AUC | Combined AUC | Probe EER | v6 EER | Combined EER |
|---|---|---|---|---|---|---|---|
| In-the-Wild | 1462 / 1514 | 0.964 | 0.907 | 0.968 | 9.1% | 18.2% | 10.0% |
| Modern TTS | 467 / 433 | 0.985 | 0.923 | 0.973 | 4.0% | 13.6% | 7.0% |
| Fake-or-Real (norm) | 465 / 465 | 0.999 | 0.982 | 0.999 | 1.0% | 6.6% | 0.9% |
| ASVspoof 2019 LA eval | 390 / 75 | 0.911 | 0.879 | 0.928 | 17.3% | 18.4% | 14.3% |

| Real-only set | Real clips | Probe flagged (at 0.351) | v6 flagged (at 0.5) | Combined flagged |
|---|---|---|---|---|
| Real speech mix (test) | 304 | 2.0% | 0.7% | 0.7% |

## Results: report half

| Set | Real / fake | Probe AUC | v6 AUC | Combined AUC | Probe EER | v6 EER | Combined EER |
|---|---|---|---|---|---|---|---|
| In-the-Wild | 1477 / 1425 | 0.980 | 0.926 | 0.976 | 5.4% | 17.3% | 8.2% |
| Modern TTS | 466 / 432 | 0.985 | 0.927 | 0.976 | 5.2% | 13.7% | 7.1% |
| Fake-or-Real (norm) | 465 / 465 | 0.999 | 0.984 | 0.999 | 1.1% | 7.2% | 1.3% |
| ASVspoof 2019 LA eval | 372 / 62 | 0.936 | 0.904 | 0.962 | 14.4% | 17.3% | 10.1% |

| Real-only set | Real clips | Probe flagged (at 0.351) | v6 flagged (at 0.5) | Combined flagged |
|---|---|---|---|---|
| Real speech mix (test) | 304 | 2.3% | 2.0% | 1.0% |

Real clips flagged and fakes caught at each model's own threshold, report half:

| Set | Probe flagged real (0.351) | v6 flagged real (0.5) | Probe caught fakes | v6 caught fakes |
|---|---|---|---|---|
| In-the-Wild | 16.9% | 6.8% | 98.5% | 70.6% |
| Modern TTS | 18.0% | 17.4% | 98.4% | 88.0% |
| Fake-or-Real (norm) | 51.0% | 23.7% | 100.0% | 99.4% |
| ASVspoof 2019 LA eval | 30.1% | 3.2% | 96.8% | 54.8% |

## Decision

**`keep_probe`.** On the decision half the probe wins on 4 of 5 sets (In-the-Wild, Modern TTS, Fake-or-Real (norm), ASVspoof 2019 LA eval) and v6 on 1 (Real speech mix (test)). Each model wins somewhere, so the combined score was tested, but it does not beat both models on Modern TTS (combined 0.973, probe 0.985, v6 0.923) in the decision half. Adopting it would make the system score worse on that set than the best of its parts, which the design lists as an anti-goal, so the probe is kept and v6 is not ported. (For information only, not the rule: mean AUC over the sets with fakes on the decision half is probe 0.965, v6 0.923, combined 0.967.)

Rules (applied on the decision half, checked on the report half): `adopt_v6` only if v6 beats the probe on every set (higher AUC; on real-only sets fewer false alarms). If each model wins somewhere, `adopt_combined` only if the combined score's AUC beats both models on **every** decision-half set with fakes (read per set, not on the mean) and on the report half it is never more than 0.01 AUC below the better model of a set. Otherwise `keep_probe`. The per-set reading follows the design's anti-goal: "The merged system scores worse on any test set than the best of its parts" is a failure even if it runs.

Sensitivity: with only the brief's exclusions (keeping the ASVspoof 2019 clips the probe saw), the decision is `keep_probe`.
