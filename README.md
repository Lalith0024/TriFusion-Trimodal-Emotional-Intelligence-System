<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <img src="docs/assets/hero.svg" width="100%" alt="TriFusion: notices when your face, voice and words disagree. Three readings on an emotion compass drift apart while an agreement gauge drops.">
</picture>

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white">
  <img alt="ONNX Runtime Web" src="https://img.shields.io/badge/ONNX_Runtime_Web-005CED?logo=onnx&logoColor=white">
  <img alt="MediaPipe" src="https://img.shields.io/badge/MediaPipe-BlazeFace-0097A7?logo=google&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-agent-1C3C3C?logo=langchain&logoColor=white">
  <img alt="Docker" src="https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white">
  <br>
  <a href="https://trifusion-trimodal-emotional-intelligence-system.streamlit.app/"><img alt="Live demo" src="https://img.shields.io/badge/Live_demo-open-C2410C"></a>
</p>

**What it is:** a web app that reads your face, your tone of voice and your words at the same time, and tells you when they don't match. Saying "I'm fine" with a sad face is exactly what it is built to catch.

> **[Live demo](https://trifusion-trimodal-emotional-intelligence-system.streamlit.app/)**: face, voice, words and the agent, all from the real models, on Streamlit Community Cloud's free tier. If it has been idle, the first visit takes a minute or two to wake up and load the models.

## See it in 10 seconds

<p align="center">
  <img src="docs/assets/demo.webp" width="100%" alt="The TriFusion demo page: a stock clip plays through the real face model in the browser and the emotion readout follows each expression.">
</p>

<table>
  <tr>
    <td width="33%"><img src="docs/assets/screen-landing.png" alt="Landing page"></td>
    <td width="33%"><img src="docs/assets/screen-live.png" alt="Live session with face, voice and words readouts"></td>
    <td width="33%"><img src="docs/assets/screen-results.png" alt="End-of-session results"></td>
  </tr>
  <tr>
    <td align="center"><sub>Landing</sub></td>
    <td align="center"><sub>Live session</sub></td>
    <td align="center"><sub>Results</sub></td>
  </tr>
</table>

<sub>First the Demo page: the bundled Pexels clip (acted expressions) runs through the real face model in the browser. Then a live session, where the same clip stands in for the webcam and a synthetic text-to-speech voice ("Honestly, I'm fine…") stands in for the mic, so voice is read by the real server model. When the face looks happy and the voice reads angry, the verdict flips to <b>Disagree</b>. No other footage of people is used.</sub>

## Why it's interesting

- **Multimodal disagreement detection.** Face, voice and words are each read separately, mapped to the same 8 emotions, fused, and then compared. The output is not only "what are you feeling" but "do your signals agree".
- **The face model runs in your browser.** BlazeFace finds the face and an EfficientNet-B0 (ONNX Runtime Web, in a Web Worker) reads it. Video never leaves the device; only the emotion probabilities are sent.
- **An agent with deterministic safety gates.** A 12-node LangGraph graph checks crisis language, caps and rate limits *before* any LLM is involved. Then a single structured-output call picks 1 of 6 replies. With no API key it falls back to written templates.
- **Real time on a laptop CPU.** Face inference takes about 45–65 ms per frame in the browser, giving roughly 6 emotion readings a second. No GPU needed.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img src="docs/assets/architecture.svg" width="100%" alt="Architecture: browser webcam to BlazeFace to EfficientNet-B0 ONNX in a Web Worker; mic to 3 second clips; server FastAPI runs Wav2Vec2 for voice and Whisper tiny then RoBERTa for words; reliability-weighted fusion and incongruence feed a LangGraph agent, whose reply returns to the UI.">
</picture>

1. **Face (browser).** The webcam frame goes to BlazeFace, then a square crop goes to EfficientNet-B0 (grayscale, 224 px, as trained). The result is smoothed and sent to the server as a small JSON tick.
2. **Voice and words (server).** The mic is cut into 3 s, 16 kHz clips; silent clips are skipped. Wav2Vec2 reads the tone. Whisper tiny transcribes, and RoBERTa reads the emotion in the transcript. Audio is processed in memory and never written to disk.
3. **Fusion.** Each channel is weighted by quality × model reliability × freshness, so a missing face or a silent mic counts less instead of breaking the result.
4. **Incongruence.** A Jensen–Shannon divergence between the channels, bounded 0–1, measures how much they disagree (for example distress on one channel and none on another).
5. **Agent.** The LangGraph agent decides whether to stay quiet, check in, escalate to crisis resources, or plan a reply. That plan is the only LLM call.

<details>
<summary><b>Mermaid version of the diagram</b></summary>

```mermaid
flowchart LR
  subgraph Browser
    cam[Webcam] --> bf[BlazeFace] --> eff[EfficientNet-B0 ONNX<br/>Web Worker]
    mic[Mic] --> clips[3 s clips, 16 kHz]
  end
  subgraph Server["Server (FastAPI)"]
    w2v[Wav2Vec2 voice]
    wh[Whisper tiny] --> rb[RoBERTa words]
    fu[Reliability-weighted fusion<br/>+ incongruence]
    ag[LangGraph agent<br/>safety gates, then 1 structured LLM call]
  end
  eff -- face probabilities --> fu
  clips --> w2v --> fu
  clips --> wh
  rb --> fu --> ag --> ui[UI]
  fu --> ui
```

</details>

<details>
<summary><b>The agent graph (12 nodes)</b></summary>

```
emotion_router            deterministic gates, no LLM
 ├─ escalate → escalation         static crisis resources (sticky for the session)
 ├─ check_in → check_in           gentle check-in after sustained incongruence
 ├─ idle / hold / capped → idle
 └─ plan → intervention_planner   the only LLM call (structured output)
        └─ breathing_exercise | grounding_technique | affirmation_generator |
           cognitive_reframe | music_recommendation | positive_reinforcement
every leaf → memory_writer → END
```

Crisis language is matched by regex before anything else. Sessions are capped at 5 generated messages, at least 30 s apart, with a process-wide limit of 10 LLM calls a minute. If the model's self-reported confidence is below 0.6, a rule-based choice replaces it. Generated text passes an output guard; on any failure, or with no key, a written template is used. See [`src/agent/`](src/agent/) and [`config/config.yaml`](config/config.yaml).

</details>

## Tech stack

| Layer | What |
|---|---|
| Browser | Vanilla JS (no framework, no build step), MediaPipe Tasks Vision (BlazeFace), ONNX Runtime Web (wasm, in a Web Worker), AudioWorklet |
| Server | Python 3.11, FastAPI + Uvicorn, PyTorch (CPU), Hugging Face Transformers, OpenAI Whisper |
| Agent | LangGraph, LangChain Groq (`openai/gpt-oss-20b`), Pydantic structured output |
| Ops | Hosted free on Streamlit Community Cloud (an `st.App` mounts the FastAPI app), Docker (CPU-only, multi-stage), strict CSP and security headers, one process, no database |

## Run it locally

You need Python 3.11 and about 2 GB of free RAM for the voice and text models.

```bash
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
sh frontend/vendor/fetch-wasm.sh       # optional: local copies of the two .wasm runtimes (else jsDelivr, SRI-checked)
uvicorn src.api.main:app --port 7860   # one worker: sessions live in memory
```

Open <http://localhost:7860>. The Demo page works without a camera. The voice and text checkpoints are downloaded from Hugging Face on first start (or ahead of time with `PYTHONPATH=. python scripts/download_models.py`).

**LLM replies (optional).** Put `GROQ_API_KEY=...` in `.env` (see [`.env.example`](.env.example)). Without it the agent still runs every gate and answers with written templates.

<details>
<summary><b>Docker</b></summary>

```bash
cp .env.example .env            # add GROQ_API_KEY if you have one
docker compose up --build api   # http://localhost:8000
```

The image is CPU-only and starts the web app above on port 7860, with the models baked in.

</details>

<details>
<summary><b>Deploy free on Streamlit Community Cloud</b></summary>

1. On [share.streamlit.io](https://share.streamlit.io), create an app from this repo with main file `dashboard/app.py`. It installs `dashboard/requirements.txt` (CPU-only torch).
2. In the app's **Settings → Secrets**, add `GROQ_API_KEY = "..."` (optional; without it the agent uses templates).
3. The models download on first start (about 900 MB, a few minutes). `/~/+/trifusion/api/v1/health` says when voice and words are ready.
4. After pushing Python changes, use **Reboot app**: the server process does not restart by itself.

</details>

<details>
<summary><b>Tests</b></summary>

```bash
pip install -r requirements-dev.txt
pytest
```

`tests/` covers fusion, incongruence, the agent graph and its safety scenarios, the live API and the app shell. `e2e/` holds a fake-webcam rig that drives Chrome and scores the in-browser face path; `evals/` holds the model evaluations behind the numbers below.

</details>

## Project structure

<details>
<summary><b>Show the tree</b></summary>

```
frontend/          the web app: HTML, CSS, JS modules, face worker, ONNX model, demo clip
  js/face-worker.js    BlazeFace + EfficientNet-B0 in a Web Worker
  media/               Pexels demo clip + CREDITS.md
src/
  api/             FastAPI app, security headers, live-session routes
  live/            session store, server-side models (Wav2Vec2, Whisper, RoBERTa), tick + summary logic
  fusion/          reliability-weighted fusion, JSD incongruence
  agent/           LangGraph graph, nodes, safety gates, output guard, prompts
  audio/ text/ vision/   model wrappers
config/            config.yaml (thresholds, agent limits), unified 8-emotion mapping
evals/             reproducible evaluations + results/*.json
tests/  e2e/       pytest suites; fake-webcam browser rig
dashboard/         Streamlit Cloud entry: serves the web app and its API (app.py), plus the older dashboard
```

</details>

## Honest numbers

Only measured figures are listed. Anything still to measure says so.

| What | Number | Notes |
|---|---|---|
| Face model, FER2013 test (7,178 images) | **0.679** accuracy · **0.676** weighted F1 · **0.644** macro F1 | EfficientNet-B0 fine-tuned here; grayscale input as trained. [`evals/results/vision_fer2013.json`](evals/results/vision_fer2013.json) |
| Face inference in the browser | **~45–65 ms** per frame | Laptop CPU, ONNX Runtime Web (wasm) |
| Face readings | **~6 per second** | Same setup |
| Demo clip | **5 / 5** expression segments matched | neutral, happy, surprised, sad, angry ([credits and per-segment table](frontend/media/CREDITS.md)) |
| Face on real video (crop calibration) | balanced accuracy 0.41 → 0.53 | RAVDESS video, 4 actors, 624 frames; tuned on 2 actors, checked on 2 unseen (0.40 → 0.47). Sad recall 0.11 → 0.53; no sad face read as happy |
| Voice model accuracy | being measured | Pretrained `superb/wav2vec2-base-superb-er` (4 classes), not fine-tuned by us |
| Words model accuracy | being measured | Pretrained `SamLowe/roberta-base-go_emotions`, mapped to the 8 shared emotions |
| Fusion / incongruence vs. human labels | being measured | No labelled multimodal test set yet |
| Server time per 5 s clip | 1.5–2.4 s | Voice + transcript + words emotion, on the free Streamlit Cloud CPU, one user. Up to 3 live sessions, 1 inference at a time |

<details>
<summary><b>Models in detail</b></summary>

| Channel | Model | Classes | Trained by us? |
|---|---|---|---|
| Face | EfficientNet-B0, exported to ONNX | 7 (FER2013) | Yes, fine-tuned on FER2013 |
| Face detector | MediaPipe BlazeFace short-range | – | No |
| Voice | `superb/wav2vec2-base-superb-er` | 4 | No, used as is |
| Speech-to-text | Whisper tiny | – | No |
| Words | `SamLowe/roberta-base-go_emotions` | 28 → 8 | No, used as is (mapped) |
| Agent LLM | Groq `openai/gpt-oss-20b`, one structured call | 1 of 6 replies | No |

Everything is mapped to one shared vocabulary: neutral, happy, sad, angry, fearful, surprised, disgusted, calm. Fusion accounts for classes a model cannot output (the face model has no "calm"), so a missing class doesn't count as disagreement.

</details>

## Limitations and ethics

- **Not a medical or diagnostic tool.** It doesn't detect lies, mental illness or "true" feelings. Expressions vary by person and culture, and disagreement between channels has many innocent causes.
- FER2013 is low-resolution, posed and imbalanced, and the face model is about 68% accurate on it. The voice and words models are used as published; their accuracy in this setting is still being measured.
- Whisper tiny is fast but mishears; a wrong transcript means a wrong words reading.
- The agent offers small wellbeing exercises, not therapy. Crisis language always returns static crisis resources, never generated text.
- **Privacy by design:** video stays in the browser, audio is processed in memory and never stored, and transcripts and emotions are not logged. Sessions live only in server memory.
- Please don't use it to judge or monitor other people without their informed consent.

## Credits

- **Demo video:** five stock clips from Pexels by Tima Miroshnichenko and Pavel Danilyuk, Pexels License. Sources and trims are in [`frontend/media/CREDITS.md`](frontend/media/CREDITS.md).
- **Datasets:** [FER2013](https://www.kaggle.com/datasets/msambare/fer2013) (face fine-tuning and evaluation), [RAVDESS](https://zenodo.org/records/1188976) (voice evaluation), [GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions) (the words model's training data).
- **Models:** [superb/wav2vec2-base-superb-er](https://huggingface.co/superb/wav2vec2-base-superb-er) (SUPERB), [SamLowe/roberta-base-go_emotions](https://huggingface.co/SamLowe/roberta-base-go_emotions), [OpenAI Whisper](https://github.com/openai/whisper), [EfficientNet](https://arxiv.org/abs/1905.11946) (via torchvision), [MediaPipe BlazeFace](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector).
- **Runtimes:** [ONNX Runtime Web](https://onnxruntime.ai/), [LangGraph](https://github.com/langchain-ai/langgraph), [FastAPI](https://fastapi.tiangolo.com/), [Groq](https://groq.com/).
