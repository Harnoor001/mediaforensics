# Model card: image content detector v1.5 (default) and clip-l14-probe v1.1

## v1.5: CLIP probe + Community Forensics

The default since December 2026 (`src/mediaforensics/weights/clip-commfor-image-v1/`). Two networks
read each image:

* **CLIP probe**, built like the v1.1 probe described below and refitted with the new images. It
  sees the whole image at 224 px.
* **Community Forensics** ViT-S/16 (`OwensLab/commfor-model-384`, MIT), fine-tuned in four rounds
  (v1.2 to v1.5). The last round used 72,544 images (31,692 AI): OpenFake training files, Open
  Images portraits, V&A posters, LAION-Mobile phone photos and Dollar Street household photos, with
  downscale, noise, photo-filter and JPEG augmentation. It reads the central 384 px at native resolution.
* **Fusion** (`fusion.json`): a weighted sum of the two logits, fitted on validation images and
  OpenFake Reddit stills. The threshold (0.64) and bands (0.25 / 0.83) are v1.1's.

| Test | v1.4 | v1.5 |
|---|---|---|
| **909-image benchmark** (461 AI, 448 real) | | |
| ROC-AUC | 0.988 | 0.987 |
| AI images scoring 70% or more | 86.1% | **89.6%** |
| &nbsp;&nbsp;FLUX.2 klein images | 74% | **81%** |
| &nbsp;&nbsp;Filtered or heavily recompressed images | 81% | **87%** |
| Real images scoring 70% or more | **1.6%** | 2.5% |
| &nbsp;&nbsp;Real posters | **2.2%** | 8.8% |
| Real images rated "inconclusive" | 8.3% | 8.5% |
| **800 OpenFake test images** (unseen generators) | | |
| ROC-AUC | 0.993 | **1.000** |
| AI images scoring 70% or more | 90.8% | **95.3%** |
| Real images scoring 70% or more | 2.0% | **0.0%** |
| **787 held-out real portraits** scoring 70% or more | 0.6% | **0.4%** |
| **Real phone photos** scoring 70% or more | | |
| &nbsp;&nbsp;2,000 web photos (LAION-Mobile) | 4.0% | **0.8%** |
| &nbsp;&nbsp;1,987 photos by blind users (VizWiz) | 0.8% | **0.2%** |

**How it was chosen.** The pass marks were fixed before training. v1.5 fails two of them: it wrongly
scores 8 of 91 real posters at 70% or more (at most 4 allowed), which also takes all real benchmark
images to 11 of 448 (at most 9 allowed). It passes the rest. The project owner released it anyway,
because it is clearly better on ordinary photos and on AI images.

**Limitations.**

* **Real posters.** About 1 in 11 scores 70% or more, mostly flat graphics, ads built on stock
  photos, and digital illustrations. Treat a high score on a poster with care.
* 48 of the 461 AI images in the benchmark still score below 70%.
* The benchmark ROC-AUC did not rise, so part of the gain on AI images comes from higher scores
  overall.
* v1.5 has not been measured on the Reddit, recompression or head-and-shoulders sets below.
* Only the central part of large images reaches Community Forensics. The heatmap shows the CLIP
  probe only. Weights are for non-commercial use, as v1.1.

Set `MF_WEIGHTS_DIR` to `weights/clip-l14-probe-v1` to go back to v1.1.

---

Everything below describes the v1.1 probe.

## Summary

| | |
|---|---|
| Task | Binary classification: is a still image fully AI-generated? |
| Architecture | Frozen OpenAI CLIP ViT-L/14 image encoder; CLS tokens of blocks 12, 16, 20 and 24 plus the 768-d projected embedding (4,864 features), standardised; L2-regularised logistic regression; Platt calibration |
| Training recipe (v1.1) | Each generator and real-photo source weighted by 1/sqrt(its image count); trained on OpenFake train + validation, with calibration, threshold and bands fitted on 5-fold out-of-fold validation scores. `mediaforensics train --no-balance-sources --no-pool-validation --version 1.0.0` reproduces v1.0 exactly |
| Input | Any RGB image. Resized to a 224 px short side and covered by up to three 224x224 crops whose logits are averaged |
| Output | Calibrated P(AI-generated); a decision threshold and two band edges (see below) |
| Weights | `src/mediaforensics/weights/clip-l14-probe-v1/` (safetensors + JSON, about 60 KB; the backbone is downloaded from Hugging Face) |
| Licence | Code MIT. Probe weights CC BY-NC 4.0, inherited from OpenFake |

<!-- CARD:START -->
## Results

| Evaluation set | Images | ROC-AUC | Balanced accuracy | AI caught at 5% FPR | Real images flagged |
|---|---|---|---|---|---|
| OpenFake validation (seen generators, out-of-fold) | 1,562 | 0.993 | 96.4% | 96.6% | 2.0% |
| OpenFake test (unseen generators) | 3,108 | 0.974 | 89.7% | 87.3% | 3.0% |
| &nbsp;&nbsp;Robustness subset, original files | 1,096 | 0.976 | 90.0% | 87.5% | 3.1% |
| &nbsp;&nbsp;Same images, social-media recompression | 1,096 | 0.980 | 91.3% | 90.3% | 3.5% |
| &nbsp;&nbsp;Same images, heavy recompression | 1,096 | 0.978 | 90.6% | 87.9% | 3.3% |
| Reddit (in the wild) | 1,545 | 0.963 | 87.4% | 83.2% | 2.9% |
| Real close-up photos of people (held out) | 787 | - | - | - | 5.7% |
| &nbsp;&nbsp;Same photos, cropped to head and shoulders | 787 | - | - | - | 6.5% |

Probe v1.1.0 on `openai/clip-vit-large-patch14`. The decision threshold (0.64) and bands (0.25 / 0.83) were set on the validation split only. The probe also trains on the validation images, so their row uses out-of-fold scores: each image is scored by a probe that did not see it, the same scores used for calibration. "Unseen generators": none of the test split's 20 generators occurs in training. Some are newer versions of trained families (GPT-image 1 -> 1.5/2, Midjourney 6 -> 7, Wan 2.2 -> 2.5); others are entirely new (Z-Image, Illustrious, Flux.2 Klein, Veo 3, Sora 2, Recraft). Real photos also come from different sources (ImageNet and DOCCI instead of LAION and Pexels). The numbers measure the pixel detector alone: file forensics are switched off, since a C2PA or IPTC declaration settles a case outright whenever it is present. "Real images flagged" is the false-positive rate at the decision threshold. The two close-up rows hold only real photos (held-out Open Images photos whose largest face covers at least 5% of the frame, then the same photos cropped to head and shoulders), so they show how often real close-ups of people are flagged. Full tables: [evaluation/README.md](evaluation/README.md).

<img src="evaluation/roc.png" width="48%" alt="ROC curves"> <img src="evaluation/scores_test.png" width="48%" alt="Score distribution">

<details><summary>Detection rate per generator (test split)</summary>

![Per-generator detection](evaluation/generators_test.png)

</details>
<!-- CARD:END -->

## Training data

[OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake)
(ComplexDataLab, 2025-2026, CC BY-NC 4.0). Rows were sampled as random parquet
row groups spread over the `core/train` shards (seeded, plan saved for
reproducibility).

* **Real:** LAION-400M photos (filtered by the dataset authors) and Pexels.
* **AI-generated:** a long tail of generators, including Stable Diffusion
  1.4/1.5/2.1/3.5, SDXL and dozens of community fine-tunes, Flux.1 and Flux.2
  variants, DALL-E 3, Imagen 3/4, GPT-image-1, Ideogram, Grok, Chroma, video
  model frames (Wan) and more.

**Augmentation** (applied identically to both classes, so file format and
size cannot be used as a shortcut): random downscale of the short side to
256-1024 px (p=0.7), Gaussian blur (p=0.1), JPEG re-encode at quality 65-100
(p=0.9), random crop position.

**Source balancing.** The AI class is a long tail: SD 2.1, SD 3.5 and Flux.1-dev
alone are a third of it. Each source is weighted by 1/sqrt(its count) and the
two classes carry equal weight, so the probe learns more from rare generators
without ignoring common ones.

**Validation pooling and calibration.** The 1,562 `core/validation` images are
also used for training. Each one is scored by a probe trained on train plus the
other four fifths of validation (5-fold cross-fitting); Platt calibration, the
threshold and the bands are fitted on those out-of-fold scores, and the shipped
probe is then trained on all 9,602 images. Test, Reddit and portrait sets are
never used for training or tuning.

**Changes from v1.0 and why.** An audit on the cached features measured the
levers below; v1.1 combines the first two. No setting was tuned on test data.

| Change (ROC-AUC) | Unseen generators | Reddit |
|---|---|---|
| v1.0 recipe | 0.965 | 0.956 |
| Source balancing only | 0.967 | 0.961 |
| Source balancing + validation pooling (v1.1) | **0.974** | **0.963** |
| Non-linear head (MLP, 256 hidden units), rejected | 0.963 | 0.951-0.957 |
| Training-set size 1k / 2k / 4k / 8k images (v1.0 recipe) | 0.917 / 0.952 / 0.955 / 0.965 | 0.952 / 0.950 / 0.944 / 0.956 |

Ranking quality keeps improving with more training images on unseen generators,
so more data is the next lever. Reddit, where 90% of the AI images are frames
from AI video, barely moves with more of the same data: only 69 of the 4,023
training AI images are video frames.

## Evaluation data

| Set | What it tests |
|---|---|
| `core/validation` | Same sources and generators as training |
| `core/test` | Different real sources (ImageNet, DOCCI) and **newer generators not in training**: Z-Image Turbo, Flux.2 Klein, GPT-image 1.5/2, Midjourney 7, Illustrious, Recraft v3, Seedream 5, Ernie-Image, Lumina, and frames from Veo 3, Sora 2 and Wan 2.5 |
| `core/test` + recompression | The same images after 1080 px / JPEG q80 ("social") and 512 px / JPEG q60 ("heavy") |
| `reddit/test` | Images collected from Reddit; the closest to real-world conditions |

Full tables and charts: [evaluation/README.md](evaluation/README.md).

## Runtime agreement

Training features were computed with OpenVINO (FP16, Intel Iris Xe). Serving
defaults to PyTorch FP32. On ten held-out OpenFake images (five real, five AI)
the two runtimes' calibrated probabilities differed by at most 0.0016 (mean
0.0005), and every image fell into the same decision band. All ten were
classified correctly: AI images scored 0.92-0.9998, real photos 0.0004-0.11.
(Measured with probe v1.0; the runtimes compute the same features, so the
agreement does not depend on the probe.)

## Decision bands

| Band | Calibrated score | Validation (out-of-fold) | Unseen generators (test) | Reddit |
|---|---|---|---|---|
| Likely AI-generated | >= 0.830 | 47% of images, 98.9% correct | 38%, 97.8% correct | 55%, 99.5% correct |
| Inconclusive | 0.254 - 0.830 | 7% | 13% | 20% |
| No AI indicators | <= 0.254 | 46%, 97.6% correct | 50%, 91.2% correct | 26%, 70.1% correct |

**How the edges are set.** The "no AI indicators" edge is the score that 2% of
validation AI images fall under, as in v1.0. The "likely AI" edge is stricter
than in v1.0: at most 1% of validation real images score above it (v1.0 used
2%). Calling a real photo of a person AI-made does more harm than missing an AI
image, so the edges are deliberately asymmetric.

**This choice was made after looking at held-out results**, so it is reported
in full. With v1.1 the 2% edge landed on the decision threshold (0.64). Both
options were compared on the test, Reddit and close-up sets before choosing:

| Held-out data | v1.0 (2% edge, 0.732) | v1.1, 2% edge (0.640) | v1.1, 1% edge (0.830), shipped |
|---|---|---|---|
| AI images rated "likely AI": unseen generators / Reddit | 71% / 66% | 82% / 78% | 73% / 68% |
| Real photos rated "likely AI": test / Reddit | 1.9% / 1.9% | 3.0% / 2.9% | 1.7% / 1.3% |
| Real close-ups of people rated "likely AI" | 3.6% | 5.7% | 2.9% |

The stricter edge is better than v1.0 on every row. The 2% edge would catch
more AI images but wrongly accuse more real people, especially in close-ups.

"Likely AI" is reliable on every set. "No AI indicators" is not proof of
authenticity: on Reddit 30% of the images in that band are actually
AI-generated, mostly frames from AI video.

## Feature ablation

The same probe trained on different CLIP features (ROC-AUC; full table in
[evaluation/ablation.md](evaluation/ablation.md)). Run with the v1.0 recipe
(no source balancing, validation not pooled), so the last row matches v1.0:

| Features | Validation | Unseen generators | Heavy recompression | Reddit |
|---|---|---|---|---|
| Final projected embedding only (UnivFD-style) | 0.939 | 0.957 | 0.956 | 0.931 |
| Layer 24 CLS only | 0.957 | 0.955 | 0.956 | 0.934 |
| Layer 16 CLS only | 0.981 | 0.955 | 0.923 | 0.882 |
| **Layers 12+16+20+24 + embedding (used)** | **0.990** | **0.965** | **0.975** | **0.956** |

Intermediate layers alone fit the training generators well but generalise
poorly; combining them with the final embedding gives the best result on every
set.

## Known limitations

* **Generators unlike the training set.** On the test split, detection at the
  decision threshold ranges from 98-100% (Illustrious, Wan 2.5) and 91% (GPT-image
  1.5, Veo 3) down to 84% (Midjourney 7), 62% (Flux.2 Klein) and 27% (Recraft
  v3). See the per-generator chart.
* **AI video frames in the wild.** On Reddit, ROC-AUC is 0.987 for still images
  but 0.946 for video frames, and 76% of AI video frames are caught at the
  threshold (93% of AI still images).
* **Large professional photos.** Most false positives are sharp 2048 px DOCCI
  photos (8% flagged versus 0.4% of ImageNet photos). The training "real" class
  is dominated by smaller web photos.
* **Recompression shifts scores upward** rather than removing the signal. On
  the like-for-like subset ranking quality holds (ROC-AUC 0.976 -> 0.978-0.980),
  but at the fixed threshold more AI images are caught (83% -> 85-86%) *and*
  slightly more large real photos are flagged (DOCCI 10% -> 10-11%). Screenshots,
  filters and repeated re-uploads were not tested.
* **Close-up photos of people.** Generators produce huge numbers of portraits,
  and casual selfies are rare among the real training photos, so real close-ups
  score higher than other real photos. Of 787 held-out Open Images photos whose
  largest face covers at least 5% of the frame, 5.7% are flagged at the decision
  threshold and 81% get "no AI indicators" (2.9-3.5% and about 90% for
  other real photos). Tight crops of a face can move a real selfie into "likely
  AI". See the experiment below.
* Trained for fully generated images. Local edits (inpainting, face swaps,
  object removal) are not the target and are often missed.
* Labels in web-scraped "real" data are not perfectly clean (some LAION photos
  are edited or synthetic), which caps measurable accuracy.

### Experiment: training on real close-ups (not shipped)

To remove the portrait bias, the probe was retrained with 2,804 Open Images
photos of people (whole photo plus a head-and-shoulders crop; 409 more for
validation, 787 held out). AI portraits in the outside sets were found by
zero-shot CLIP tagging (`scripts/content_breakdown.py`; v1 per content type in [evaluation/content_breakdown.md](evaluation/content_breakdown.md)).

| | v1.0 (shipped then) | A: `train --portraits` | B: face crops at weight 0.5, plus 3,412 more OpenFake train files |
|---|---|---|---|
| Held-out real close-ups, "no AI indicators" (whole / face crop) | 80.2% / 80.4% | 97.2% / 97.8% | 95.6% / 95.4% |
| Outside real photos of people not cleared (ImageNet + Reddit, 154) | 22.7% | 25.3% | 18.8% |
| AI portraits vs all real photos, ROC-AUC (test + Reddit, 307 AI) | 0.958 | 0.930 | 0.945 |
| AI portraits rated "likely AI" | 66.4% | 63.2% | 66.1% |
| DOCCI real photos wrongly "likely AI" (519) | 5.4% | 10.2% | 9.2% |
| ROC-AUC: OpenFake test / Reddit | 0.965 / 0.956 | 0.961 / 0.951 | 0.962 / 0.962 |

Both variants clear real close-ups from the *same source* (Open Images), but
the gain barely carries over to other real photos of people, and each one costs
something elsewhere: AI portraits are ranked less well against real photos, and
more large professional photos (DOCCI) are called "likely AI". Neither variant
was shipped (this experiment predates v1.1). Fixing this properly needs modern real phone photos of people
(selfies with today's camera processing) in training, which no freely
downloadable dataset used here provides in bulk.

## Edit detector: clip-l14-edit v1

| | |
|---|---|
| Task | Were a still image's pixels rendered by an AI model? Targets real photos re-rendered or edited by AI photo editors, which keep the scene but leave generator texture in every pixel |
| Architecture | Same frozen CLIP ViT-L/14 and the same 4,864 features as the content detector, computed on 224x224 patches cut **without resizing** (long side capped at 1536 px; 2x2 to 3x3 patches spread over the image); L2-regularised logistic regression on patches; image score = mean patch logit, Platt-calibrated |
| Training data | Pico-Banana-400K (Apple, CC BY-NC-ND 4.0): Open Images photos paired with edits made by Gemini 2.5 Flash Image ("Nano Banana"), about a third of them edits of people (pose, clothing, accessories, expression, age). Stylised edits (cartoon, sketch, toy figure) are excluded when sampling; 43 of the 3,000 pairs (1.4%) are such edits left over from the pilot sample. OpenFake train files add diverse real photos (LAION and Pexels). Fully generated images are deliberately left out (see below); the content detector covers them |
| Shortcut prevention | Every image, real or AI, gets the same augmentation: long side capped at a random 1024-2048 px, random rescale 0.5-1.0 with a random filter (p=0.6), JPEG q60-100 (p=0.7); patch positions are random. Two shortcuts were found and removed during development: a pilot that resized only the real photos learned that processing and flagged 39% of outside real photos; a version that also trained on fully generated images learned their content (close-up portraits) and flagged 5% of outside real photos. Without them: 0% of the same 80 outside photos |
| Splits | Edit pairs split by pair (70% train / 10% validation / 20% test), so a photo and its edit never straddle splits. Calibration, threshold and bands come from validation images only. "Outside" = OpenFake test files (ImageNet and DOCCI photos, 20 newer generators), never used for training or tuning |
| Weights | `src/mediaforensics/weights/clip-l14-edit-v1/` (safetensors + JSON) |

<!-- EDIT-CARD:START -->
### AI-edited photos

AI photo editors such as Gemini re-render a real photo, so its content still looks
real and the content detector alone misses most edits. The pixel-level edit detector
scores 224 px patches at full resolution. Share of images that get a 'likely AI'
verdict, without any help from file metadata:

| Evaluation set | 'Likely AI', content detector only | 'Likely AI', both detectors | Real photos wrongly 'likely AI' (content only / both) | Real photos 'inconclusive' |
|---|---|---|---|---|
| Gemini edits of real photos (held-out pairs) | 22.8% | 98.7% | 2.5% / 2.8% | 13.1% |
| edits of people only | 30.0% | 99.5% | 3.4% / 3.9% | 14.8% |
| OpenFake validation: LAION/Pexels photos vs fully generated images | 89.2% | 91.5% | 0.4% / 0.4% | 7.0% |
| Outside: ImageNet/DOCCI photos vs 20 newer generators | 74.2% | 75.2% | 1.2% / 1.2% | 7.8% |

For the edit rows, the real photos are the unedited originals of the same pictures.

Held-out Gemini edits flagged by the edit detector: 99.6% of original files, 98.1% after a screenshot, 94.7% after social-media recompression. Full tables: [evaluation/edits/README.md](evaluation/edits/README.md).
<!-- EDIT-CARD:END -->

**Known limitations of the edit detector**

* **Phone beauty modes and AI filters** (skin smoothing, Snapchat or Instagram
  filters, "AI enhance") re-render pixels too. The detector cannot tell a
  filter from an editor and may flag such selfies; the verdict text says "a
  real photo edited or re-rendered with AI", not "fake".
* **Local paste-in edits** (inpainting that leaves the rest of the file
  untouched, e.g. Photoshop Generative Fill on a few hundred pixels) affect few
  patches and may be missed. The editors it was trained on re-render the whole
  frame.
* **One editor family.** Edits come from Gemini 2.5 Flash Image. Other editors
  (GPT-image, Flux Kontext, Qwen-Image-Edit) were not in training.
* **Very small images** (under about 400 px) give few patches and noisier scores.
* **Heavy recompression can erase the traces.** Screenshots and typical
  social-media JPEGs keep them (98% and 95% of held-out edits caught), but a
  Gemini edit re-encoded by a chat app as low-quality WebP (about 0.3 bits per
  pixel) scored 0%. Training did not include WebP compression.

## Intended use

Triage and research: flag images for human review, study detector
behaviour, teach image forensics. Not intended as sole evidence in legal,
employment, journalistic or moderation decisions about individuals.
