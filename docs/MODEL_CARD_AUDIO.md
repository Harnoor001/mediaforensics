# Model card: xlsr300m-speech-probe v1

## Summary

| | |
|---|---|
| Task | Binary classification: is the speech in a clip synthetic (text-to-speech or voice conversion)? |
| Architecture | Frozen `facebook/wav2vec2-xls-r-300m` encoder; mean and standard deviation over time of selected hidden layers per 4 s window, standardised; L2-regularised logistic regression; clip score = mean window logit; Platt calibration |
| Input | Any audio the decoder accepts, mixed to mono, resampled to 16 kHz, leading/trailing silence trimmed, cut into 4 s windows with a 2 s hop |
| Output | Calibrated P(synthetic) per clip and per window (timeline); a decision threshold and two band edges |
| Weights | `src/mediaforensics/weights/xlsr300m-speech-probe-v1/` (safetensors + JSON; the encoder is downloaded from Hugging Face) |
| Licence | Code MIT. Probe weights CC BY-NC 4.0, inherited from MLAAD; other training data is ODC-By 1.0, CC BY 4.0 or CC BY(-SA) |

<!-- RESULTS:START -->
<!-- RESULTS:END -->

## Intended use

Triage of recordings that may contain cloned or synthesised voices, as one
input to a human review, together with provenance (C2PA, metadata), context
and listening. The timeline points reviewers at the passages worth hearing.

**Not for:** automated decisions about people (hiring, benefits, policing),
authenticating speakers (this is not a speaker-verification system), or proof
in disputes. A low score does not show that a recording is authentic.

## Ethical considerations

* False positives can hurt real people: a genuine recording called "likely
  synthetic" can be used to dismiss real evidence. The 2% validation tails
  keep the "likely synthetic" band conservative, and the inconclusive band is
  deliberately wide; report the band, not a bare probability.
* Accuracy differs by language, recording conditions and speaker groups. The
  training data is mostly English (plus no German in training at all), adult,
  read or studio speech; see the limitations.
* The training corpora consist of public-domain audiobooks, crowdsourced read
  speech and publicly released anti-spoofing benchmarks; In-the-Wild contains
  real and deepfaked speech of public figures and is used for evaluation only.
