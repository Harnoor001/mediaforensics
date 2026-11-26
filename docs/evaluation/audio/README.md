# Audio evaluation: synthetic speech and voice-clone detection

Probe v1.0.0 on `facebook/wav2vec2-xls-r-300m` layers [4, 6, 8] (audio-windows-4s-mean+std). Decision threshold 0.351; bands 0.323 / 0.589 (2% validation tails). All numbers are per clip; file forensics are off.

## Results

| Evaluation set | Clips | ROC-AUC (95% CI) | EER (95% CI) | Balanced accuracy | Spoof caught at 5% FPR | Real flagged | Spoof caught |
|---|---|---|---|---|---|---|---|
| Validation (all sources) | 3,435 | 0.994 (0.992-0.996) | 3.0% (2.4%-3.4%) | 97.2% | 98.3% | 3.6% | 98.0% |
| Validation: systems not used for training | 2,035 | 0.988 (0.983-0.992) | 4.0% (3.2%-5.0%) | 96.1% | 96.7% | 4.4% | 96.7% |
| ASVspoof 2019 LA: training systems, unseen speakers | 576 | 0.995 (0.991-0.999) | 3.5% (1.5%-5.4%) | 96.2% | 97.0% | 5.1% | 97.5% |
| ASVspoof 2019 LA: held-out systems A10, A17-A19 | 810 | 0.790 (0.763-0.816) | 29.3% (26.5%-32.7%) | 69.5% | 44.0% | 5.1% | 44.0% |
| ASVspoof 5: held-out attacks A25-A32 | 640 | 0.981 (0.971-0.989) | 6.7% (4.8%-9.1%) | 91.2% | 87.4% | 14.8% | 97.1% |
| MLAAD English: 15 held-out TTS systems | 2,174 | 0.999 (0.999-1.000) | 1.3% (1.0%-2.0%) | 98.6% | 99.5% | 1.2% | 98.3% |
| MLAAD German: 15 systems (cross-language) | 1,566 | 0.978 (0.968-0.985) | 5.5% (4.3%-7.1%) | 95.0% | 94.2% | 3.9% | 94.0% |
| In-the-Wild (real-world deepfakes) | 5,994 | 0.981 (0.978-0.985) | 6.4% (5.8%-7.0%) | 93.8% | 92.7% | 4.4% | 92.0% |
| LibriSpeech test-clean/other (real only) | 600 | - | - | - | - | 0.2% | - |
| People's Speech test (real only: lectures, meetings, radio) | 400 | - | - | - | - | 3.8% | - |

## Decision bands

| Set | Likely synthetic (>= 0.59): share, precision | Inconclusive | No indicators (<= 0.32): share, precision |
|---|---|---|---|
| Validation (all sources) | 51.7%, 98.1% | 1.7% | 46.6%, 97.7% |
| Validation: systems not used for training | 39.0%, 96.0% | 2.4% | 58.6%, 97.7% |
| ASVspoof 2019 LA: training systems, unseen speakers | 34.9%, 96.5% | 3.0% | 62.2%, 98.6% |
| ASVspoof 2019 LA: held-out systems A10, A17-A19 | 20.5%, 95.8% | 7.2% | 72.3%, 60.2% |
| ASVspoof 5: held-out attacks A25-A32 | 55.6%, 91.9% | 4.1% | 40.3%, 96.5% |
| MLAAD English: 15 held-out TTS systems | 67.2%, 99.8% | 1.1% | 31.6%, 96.8% |
| MLAAD German: 15 systems (cross-language) | 49.5%, 98.1% | 2.5% | 48.0%, 93.5% |
| In-the-Wild (real-world deepfakes) | 34.1%, 96.3% | 3.5% | 62.4%, 95.5% |
| LibriSpeech test-clean/other (real only) | 0.0%, - | 0.3% | 99.7%, 100.0% |
| People's Speech test (real only: lectures, meetings, radio) | 2.2%, 0.0% | 1.8% | 96.0%, 100.0% |

## Same test clips after one random lossy re-encode

MP3 32-192 kbit/s, AAC 48-160 kbit/s or Opus 12-64 kbit/s, drawn per clip.

| Evaluation set | Clips | ROC-AUC (95% CI) | EER (95% CI) | Balanced accuracy | Spoof caught at 5% FPR | Real flagged | Spoof caught |
|---|---|---|---|---|---|---|---|
| ASVspoof 2019 LA: training systems, unseen speakers | 576 | 0.996 (0.993-0.999) | 3.5% (1.7%-5.7%) | 95.7% | 96.5% | 6.1% | 97.5% |
| ASVspoof 2019 LA: held-out systems A10, A17-A19 | 810 | 0.764 (0.736-0.793) | 31.0% (27.9%-33.8%) | 68.8% | 40.8% | 6.1% | 43.8% |
| MLAAD English: 15 held-out TTS systems | 2,174 | 0.998 (0.997-0.999) | 2.0% (1.4%-3.0%) | 97.9% | 99.3% | 2.4% | 98.3% |
| MLAAD German: 15 systems (cross-language) | 1,566 | 0.977 (0.968-0.985) | 5.6% (4.3%-6.8%) | 94.8% | 93.8% | 4.1% | 93.6% |
| People's Speech test (real only: lectures, meetings, radio) | 400 | - | - | - | - | 4.0% | - |

## ASVspoof 5 by codec condition (test speakers, all attacks)

| Codec condition | Clips | EER | Real flagged | Spoof caught |
|---|---|---|---|---|
| - | 187 | 1.6% | 7.4% | 99.2% |
| C01 | 62 | 4.7% | 15.4% | 97.2% |
| C02 | 57 | 5.1% | 13.6% | 100.0% |
| C03 | 42 | 4.5% | 5.0% | 90.9% |
| C04 | 72 | 14.0% | 50.0% | 98.3% |
| C05 | 50 | 7.5% | 10.0% | 100.0% |
| C06 | 46 | 0.0% | 6.7% | 100.0% |
| C07 | 53 | 12.8% | 52.9% | 100.0% |
| C08 | 54 | 9.3% | 23.8% | 93.9% |
| C09 | 57 | 5.2% | 7.1% | 93.1% |
| C10 | 57 | 1.4% | 5.0% | 97.3% |
| C11 | 60 | 4.9% | 14.8% | 100.0% |

## ASVspoof 2019 LA held-out systems

![ASVspoof 2019 LA held-out systems](systems_asv19_heldout.png)

| System | Native rate | Clips | Caught at threshold | In 'likely' band | Median score |
|---|---|---|---|---|---|
| A10 | 16 kHz | 102 | 90.2% | 77.5% | 0.86 |
| A17 | 16 kHz | 114 | 55.3% | 46.5% | 0.54 |
| A18 | 16 kHz | 107 | 17.8% | 13.1% | 0.02 |
| A19 | 16 kHz | 113 | 15.9% | 11.5% | 0.01 |

## ASVspoof 5 held-out attacks

![ASVspoof 5 held-out attacks](systems_asv5_heldout.png)

| System | Native rate | Clips | Caught at threshold | In 'likely' band | Median score |
|---|---|---|---|---|---|
| A28 | 16 kHz | 48 | 100.0% | 100.0% | 1.00 |
| A29 | 16 kHz | 35 | 100.0% | 100.0% | 1.00 |
| A31 | 16 kHz | 37 | 100.0% | 100.0% | 1.00 |
| A26 | 16 kHz | 47 | 97.9% | 97.9% | 1.00 |
| A25 | 16 kHz | 44 | 97.7% | 97.7% | 1.00 |
| A27 | 16 kHz | 42 | 95.2% | 92.9% | 1.00 |
| A30 | 16 kHz | 46 | 93.5% | 87.0% | 0.98 |
| A32 | 16 kHz | 43 | 93.0% | 90.7% | 0.95 |

## MLAAD English held-out systems

![MLAAD English held-out systems](systems_mlaad_heldout.png)

| System | Native rate | Clips | Caught at threshold | In 'likely' band | Median score |
|---|---|---|---|---|---|
| Indri-TTS-0.1 | 16 kHz | 100 | 100.0% | 100.0% | 1.00 |
| Kitten-TTS-Nano-0.1 | 16 kHz | 100 | 100.0% | 100.0% | 1.00 |
| Microsoft VibeVoice 1.5B | 16 kHz | 100 | 100.0% | 100.0% | 1.00 |
| Openaudio-S1-Mini | 16 kHz | 100 | 100.0% | 100.0% | 1.00 |
| OuteTTS | 16 kHz | 100 | 100.0% | 100.0% | 1.00 |
| Qwen2.5-Omni | 16 kHz | 100 | 100.0% | 99.0% | 0.99 |
| SoulX-Podcast | 16 kHz | 100 | 100.0% | 99.0% | 0.99 |
| Step-Audio-EditX | 16 kHz | 100 | 100.0% | 100.0% | 1.00 |
| Supertonic | 16 kHz | 100 | 100.0% | 100.0% | 1.00 |
| optispeech | 16 kHz | 99 | 100.0% | 96.0% | 0.98 |
| orpheus-tts-0.1-finetune | 16 kHz | 100 | 100.0% | 100.0% | 1.00 |
| parler_tts_large_v1 | 16 kHz | 100 | 98.0% | 98.0% | 1.00 |
| FireRedTTS-2.0 | 16 kHz | 100 | 97.0% | 97.0% | 0.99 |
| minimax_speech-2.6-hd | 16 kHz | 100 | 95.0% | 92.0% | 0.99 |
| VoxCPM-1.5 | 16 kHz | 100 | 85.0% | 78.0% | 0.83 |

## MLAAD German systems

![MLAAD German systems](systems_mlaad_de.png)

| System | Native rate | Clips | Caught at threshold | In 'likely' band | Median score |
|---|---|---|---|---|---|
| Cartesia.ai (Sonic-3) | 16 kHz | 55 | 100.0% | 96.4% | 1.00 |
| Edge-TTS | 16 kHz | 64 | 100.0% | 100.0% | 1.00 |
| Higgs-Audio-V2 | 16 kHz | 60 | 100.0% | 100.0% | 0.99 |
| Kartoffelbox | 16 kHz | 50 | 100.0% | 98.0% | 0.99 |
| NVidia Magpie-TTS Multilingual | 16 kHz | 54 | 100.0% | 100.0% | 1.00 |
| OuteTTS | 16 kHz | 54 | 100.0% | 100.0% | 1.00 |
| RVC | 16 kHz | 54 | 100.0% | 98.1% | 1.00 |
| Resemble.ai (April 12th, 2025) | 16 kHz | 54 | 100.0% | 98.1% | 1.00 |
| facebook_mms-tts-deu | 16 kHz | 51 | 100.0% | 100.0% | 0.99 |
| CaroTTS | 16 kHz | 58 | 98.3% | 98.3% | 0.97 |
| Kani-TTS-370M | 16 kHz | 53 | 98.1% | 88.7% | 0.95 |
| Chatterbox Multilingual | 16 kHz | 52 | 98.1% | 94.2% | 0.99 |
| FishTTS | 16 kHz | 52 | 98.1% | 98.1% | 0.99 |
| Llasa-1B-Multilingual | 16 kHz | 53 | 94.3% | 92.5% | 1.00 |
| griffin_lim | 16 kHz | 64 | 32.8% | 25.0% | 0.11 |

## Shortcut checks (training split)

ROC-AUC of one clip property alone (max of either direction; 0.5 = no information). Native sample rate and codec are categorical and scored by target encoding on the same clips, an optimistic bound. The probe never sees these properties directly: silence is trimmed, windows are standardised and everything is resampled to 16 kHz. Leading/trailing silence is measured on the decoded file; level after any training degradation.

| Corpus | Clips | Leading silence | Trailing silence | Duration | Speech length | Level | Native rate | Codec | Probe | Probe vs. silence (bona fide, r) |
|---|---|---|---|---|---|---|---|---|---|---|
| asv19 | 1549 | 0.96 | 0.66 | 0.61 | 0.59 | 0.60 | 0.50 | 0.50 | - | - |
| asv5 | 1065 | 0.51 | 0.53 | 0.50 | 0.51 | 0.60 | 0.50 | 0.56 | - | - |
| mlaad | 3772 | 0.94 | 0.83 | 0.53 | 0.52 | 0.68 | 0.50 | 0.50 | - | - |

## Shortcut checks (test split)

ROC-AUC of one clip property alone (max of either direction; 0.5 = no information). Native sample rate and codec are categorical and scored by target encoding on the same clips, an optimistic bound. The probe never sees these properties directly: silence is trimmed, windows are standardised and everything is resampled to 16 kHz. Leading/trailing silence is measured on the decoded file; level after any training degradation.

| Corpus | Clips | Leading silence | Trailing silence | Duration | Speech length | Level | Native rate | Codec | Probe | Probe vs. silence (bona fide, r) |
|---|---|---|---|---|---|---|---|---|---|---|
| asv19 | 1012 | 0.77 | 0.70 | 0.59 | 0.56 | 0.51 | 0.50 | 0.50 | 0.855 | 0.07 |
| asv5 | 797 | 0.50 | 0.53 | 0.51 | 0.51 | 0.51 | 0.50 | 0.58 | 0.986 | 0.04 |
| itw | 5994 | 0.63 | 0.64 | 0.62 | 0.61 | 0.65 | 0.50 | 0.50 | 0.981 | 0.09 |
| mlaad | 3976 | 0.81 | 0.83 | 0.52 | 0.51 | 0.71 | 0.50 | 0.50 | 0.991 | -0.24 |
