# evals/ — unimodal evaluation suite

Plain Python scripts, fixed seed (0), CPU capped at 4 threads. Each one writes
`evals/results/<name>.json` (metrics, n, protocol, command; tracked in git) and
caches per-sample model outputs in `evals/cache/<name>.npz` (gitignored) so the
fusion evaluation can reuse them without running any model again.

Run from the repo root:

```bash
PYTHONPATH=. venv/bin/python evals/vision_fer2013.py   # ~6 min
PYTHONPATH=. venv/bin/python evals/audio_ravdess.py    # ~5 min
PYTHONPATH=. venv/bin/python evals/text_goemotions.py  # ~2 min (first run downloads the split)
```

(`agent_adherence.py` is a separate check of the LLM planner; see its docstring.)

## What each evaluation measures

| Script | Model (provenance) | Data | Scored in |
|---|---|---|---|
| `vision_fer2013.py` | `models/vision/efficientnet_fer2013.pth`, EfficientNet-B0 **fine-tuned in this project** | FER2013 test split, n = 7178 | FER2013's own 7 classes |
| `audio_ravdess.py` | `AudioInference` as it loads today = `superb/wav2vec2-base-superb-er`, **pretrained, used as-is** (IEMOCAP, 4 classes) | RAVDESS speech, 24 actors, n = 1440 | the 4 classes the model supports |
| `text_goemotions.py` | `TextInference` = `SamLowe/roberta-base-go_emotions`, **pretrained, used as-is** | GoEmotions test split, single-label rows | unified 8 classes + valence |

**Vision.** Preprocessing is in one function, `fer_preprocess()` in
`evals/vision_fer2013.py`: grayscale replicated to 3 channels, Resize 224x224
bilinear, ToTensor, ImageNet mean/std (what the model was trained with).
Reports accuracy, macro/weighted F1, per-class precision/recall, confusion
matrix and mean probability per gold class. The live path
(`src/vision/inference.py`) currently feeds an RGB colour crop; it should call
this same function so live and evaluation share one preprocessing.

**Audio.** A ZERO-SHOT CROSS-CORPUS evaluation of a public IEMOCAP model on
RAVDESS; nothing was trained on RAVDESS. Clips are read with soundfile and
resampled with `to_mono_16k` (`src/pipeline/result_contract.py`). Two scorings:
`as_loaded` (exactly `AudioInference.predict`, including the feature extractor
the loader returns) and `public_preprocessing` (same weights, raw waveform, as
the public checkpoint's `preprocessor_config.json` specifies). Reports, for
both: accuracy and macro-F1 on neutral/happy/sad/angry (a) excluding RAVDESS
"calm" and (b) with calm mapped to neutral, all clips and gate-passed clips;
(c) what the model predicts for calm, fearful, disgust and surprised; the
fraction of clips the speech gate (`audio_quality`) rejects; and per-actor
accuracy (mean, std, min, max).

**Text.** GoEmotions `simplified` test split, single-label rows only; gold =
`GOEMOTIONS_TO_UNIFIED[label]`; prediction = argmax of
`TextInference.predict(text)["probabilities"]`. Reports accuracy, macro-F1,
per-class recall in the 8-class space, accuracy per GoEmotions label, and
valence accuracy (positive = happy, calm; negative = sad, angry, fearful,
disgusted; neutral = neutral, surprised).

## Cache format (`evals/cache/<name>.npz`)

`ids` (sample id: relative file path or GoEmotions id), `gold` (unified label),
`probs` (N x 8 float32 in `config.emotions.UNIFIED_EMOTIONS` order; classes a
model cannot output are 0), `available` (bool: would the live pipeline use this
sample), `supported` (unified classes the model can output), `emotions` (the
column order). Extras: audio adds `probs_public_preprocessing`, `gate_status`,
`quality`, `actor`, `intensity`; text adds `goemotions_label`.

## Results

RESULTS_PLACEHOLDER

## Datasets, sources and licences

- **FER2013** — Goodfellow et al., "Challenges in Representation Learning"
  (ICML 2013 workshop), distributed through the Kaggle competition of that
  name. No open licence is attached; the Kaggle terms allow research use only.
  Used from `data/raw/fer2013/test` (not redistributed).
- **RAVDESS** — Livingstone & Russo (2018), PLoS ONE 13(5): e0196391,
  Zenodo doi:10.5281/zenodo.1188976. Licence CC BY-NC-SA 4.0 (non-commercial).
  Used from `data/raw/ravdess` (not redistributed).
- **GoEmotions** — Demszky et al. (2020), ACL. Hugging Face dataset
  `google-research-datasets/go_emotions` (config `simplified`, split `test`),
  source repository github.com/google-research/google-research/tree/master/goemotions
  (Apache 2.0). Downloaded into `evals/cache/hf/` (gitignored). If the hub is
  unreachable the script reads `data/test.tsv` from that GitHub repository and
  records the source in the result file.

## Limits

- **FER2013 label noise.** Human agreement on FER2013 is commonly cited at
  about 65% (Goodfellow et al. 2013); low-resolution 48x48 faces, several
  mislabelled or non-face images, and only 111 "disgust" test images. Lab
  photos are not webcam frames: these numbers do not measure live accuracy.
- **Cross-corpus audio.** IEMOCAP (improvised and scripted dyadic speech) vs
  RAVDESS (two acted sentences, North American actors). Only 4 of 8 emotions
  are supported; calm, fearful, disgust and surprised can never be predicted.
- **Label-mapped text.** The 28 GoEmotions labels are collapsed onto 8 classes
  by a hand-written mapping (`config/emotions.py`); the score measures the
  model plus that mapping. The checkpoint was trained on the GoEmotions train
  split, so this is in-domain; conversational speech transcripts differ from
  Reddit comments.
- One run, no confidence intervals beyond the per-actor spread.
