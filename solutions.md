# TriFusion Solution Roadmap

## Why this document exists

This is the implementation path for turning TriFusion from a promising demo into a system that is measurable, understandable, faster, and more reliable.

The order matters. We should not begin by changing every model or redesigning the dashboard. First, we must prove what is running. Then we test every modality separately. After that, we improve speed and accuracy. Fusion and the WellnessAgent come later because they depend on all earlier stages.

This roadmap is based on the problems listed in `problems.md` and the current project architecture.

---

## The complete path

```text
START
  |
  v
[1. Make model loading truthful]
  |
  v
[2. Add measurements and diagnostic output]
  |
  v
[3. Prove camera and microphone input quality]
  |
  v
[4. Test each model separately]
  |
  +-------------------------------+
  |                               |
  v                               v
[5. Fix vision]              [6. Fix audio + text]
  |                               |
  +---------------+---------------+
                  |
                  v
        [7. Make the pipeline real-time]
                  |
                  v
       [8. Add stable temporal output]
                  |
                  v
       [9. Build reliability-aware fusion]
                  |
                  v
     [10. Make incongruence responsible]
                  |
                  v
       [11. Put safety gates on agent]
                  |
                  v
    [12. Fix persistence and API contract]
                  |
                  v
    [13. Add production tests and release gates]
                  |
                  v
             PRODUCTION DEMO
```

The simple rule is:

> Do not fix fusion before proving the three modality outputs. Do not fix the agent before proving fusion. Do not claim accuracy before measuring it on real examples.

---

# Phase 0: Define what “working” means

## Goal

Before writing code, agree on measurable expectations. “Real-time” and “correct” must have numbers attached to them.

## Decisions to make

### Target hardware

Pick the machines the demo must support:

- Apple Silicon Mac
- NVIDIA GPU machine
- CPU-only laptop
- Cloud container

Performance will be different on each one. A single FPS promise cannot cover all hardware.

### Target use case

Choose the main use case:

- One person sitting in front of a laptop camera
- English speech only
- One face at a time
- Indoor lighting
- Short wellness/coaching sessions

Do not promise support for crowds, phone cameras, outdoor environments, multiple languages, or clinical use until those cases are tested.

### Initial success targets

Use targets like these for the first production-quality demo:

| Area | First target |
|---|---:|
| Camera preview | 24 FPS or better |
| Vision inference | 8-15 predictions per second |
| Audio emotion update | Every 1-2 seconds |
| Text update | Within 2 seconds after speech |
| Fusion update | Within 250 ms after new modality data |
| UI update | 2-4 times per second |
| Wrong label flicker | No label change from one weak frame |
| Unknown/uncertain behavior | Shown when confidence or input quality is low |
| Model startup status | Exact model and version visible |

These are starting targets, not final scientific accuracy claims.

## Output of Phase 0

Create a short acceptance document containing:

- supported device;
- supported environment;
- expected latency;
- expected update rate;
- minimum quality threshold;
- what the product will not claim.

## Exit condition

The team can answer: “How will we know the next build is better?”

---

# Phase 1: Make model loading truthful

## Why this comes first

Right now, we cannot correctly diagnose output because the application can silently use fallback models. Until model identity is certain, every accuracy discussion is unreliable.

## Implementation path

### Step 1.1: Fix checkpoint validation

Change `src/pipeline/startup_validator.py` so it returns:

```python
return len(missing) == 0, missing
```

Validation must check the actual required files, not only whether a directory exists.

For Hugging Face model directories, check for at least:

```text
config.json
model.safetensors OR pytorch_model.bin
preprocessor/tokenizer files required by that model
```

### Step 1.2: Create a model status object

Each inference class should expose metadata like:

```json
{
  "modality": "audio",
  "requested_source": "models/audio/wav2vec2_ravdess",
  "loaded_source": "superb/wav2vec2-base-superb-er",
  "mode": "fallback",
  "label_count": 4,
  "device": "mps",
  "ready": true,
  "warning": "Fallback model does not support all 8 TriFusion emotions"
}
```

Use three clear modes:

- `trained`
- `fallback`
- `simulation`

### Step 1.3: Show readiness in the dashboard

At the top of the Live Dashboard, show:

```text
VISION  trained   efficientnet_fer2013.pth   MPS
AUDIO   fallback  superb/wav2vec2...          MPS
TEXT    fallback  SamLowe/roberta...          MPS
FUSION  trained   fusion_mlp.pth              MPS
```

Do not hide warnings inside terminal logs.

### Step 1.4: Decide live-mode policy

Use this policy:

```text
All intended checkpoints available -> Full live mode
One fallback active              -> Development mode with warning
Critical model cannot load       -> Block live mode
Simulation requested             -> Simulation mode with permanent banner
```

## Files likely involved

- `src/pipeline/startup_validator.py`
- `src/pipeline/manager.py`
- `src/vision/inference.py`
- `src/audio/inference.py`
- `src/text/inference.py`
- `src/fusion/inference.py`
- `dashboard/pages/1_Live_Dashboard.py`
- `src/api/main.py`

## Exit condition

One dashboard screenshot and one structured log record can prove exactly which models, labels, checkpoints, and devices are active.

---

# Phase 2: Add measurements before optimization

## Why this comes second

The current FPS number measures incoming camera frames. It does not tell us how fast face inference, audio inference, fusion, or the UI is running.

We need measurements before deciding what to optimize.

## Implementation path

### Step 2.1: Timestamp every stage

For each result, store:

```json
{
  "captured_at": 0,
  "inference_started_at": 0,
  "inference_finished_at": 0,
  "published_at": 0,
  "latency_ms": 0,
  "source_age_ms": 0
}
```

Use a monotonic clock for durations and a wall-clock timestamp for display.

### Step 2.2: Track different rates separately

Create separate metrics:

| Metric | Meaning |
|---|---|
| Capture FPS | Frames received from WebRTC |
| Vision FPS | Completed vision predictions |
| Audio rate | Completed audio predictions per second |
| STT latency | Time taken by Whisper |
| Text latency | Time taken by RoBERTa |
| Fusion rate | Completed fused outputs per second |
| UI refresh rate | Dashboard render frequency |
| End-to-end age | Age of the oldest modality used in fusion |

### Step 2.3: Record failures and skipped work

Count:

- dropped video frames;
- no-face frames;
- silent audio windows;
- failed transcriptions;
- model exceptions;
- fallback-model use;
- stale modality results;
- LLM request timeouts.

### Step 2.4: Add a developer diagnostics panel

The production user does not need every metric all the time. Add a developer mode that shows the full pipeline health.

Example:

```text
Capture: 29.8 FPS
Vision: 7.4 FPS / 82 ms average
Audio: 1.6 updates/sec / 410 ms average
Whisper: 1,280 ms
Text: 94 ms
Fusion: 9.8 updates/sec / source age 2,740 ms
Agent: 1,620 ms network latency
```

## Exit condition

Run a five-minute session and produce a latency report. The report must identify the slowest stage without guessing.

---

# Phase 3: Prove camera and microphone input quality

## Why this comes before model replacement

A good model cannot fix a bad face crop, a silent microphone, incorrect audio sampling, or a broken browser permission.

## Camera implementation path

### Step 3.1: Choose one preview owner

For the current Streamlit design, WebRTC should own the live preview. The pipeline should receive frames for inference and return only result metadata and overlay information.

Remove or complete the unused `_display_frame` path. Do not maintain two unclear display flows.

### Step 3.2: Add camera health checks

Measure and display:

- permission granted;
- frame width and height;
- capture FPS;
- face detected or not;
- face bounding-box size;
- blur score;
- brightness score;
- head pose if available.

### Step 3.3: Save diagnostic face crops

In developer mode only, allow saving a short set of face crops used by the model. This lets the team verify that the model receives a centered, correctly colored, complete face.

Do not enable this by default. Face images are sensitive data.

## Microphone implementation path

### Step 3.4: Use one active input source

For browser deployment, use WebRTC audio. Remove the unused `AudioRecorder` initialization from this path or place both implementations behind an explicit adapter.

### Step 3.5: Validate the waveform

Before emotion inference, measure:

- sample rate;
- channel count;
- minimum and maximum amplitude;
- RMS volume;
- clipping percentage;
- silence ratio;
- window duration.

### Step 3.6: Add voice activity detection

Do not run Wav2Vec2 and Whisper continuously on silence. Use voice activity detection to create speech segments.

Possible choices:

- WebRTC VAD for a lightweight option;
- Silero VAD for stronger speech detection;
- a simple RMS gate for the first diagnostic build.

## Exit condition

The system must correctly show these states:

```text
Camera ready / no face / face too small / image too dark / image blurry
Microphone ready / silence / speech detected / clipping / noisy input
```

---

# Phase 4: Test every modality separately

## Why isolation matters

If the fused result is wrong, we must know whether vision, audio, text, or fusion caused it. The current dashboard makes this difficult because all parts run together.

## Build an evaluation harness

Create a script or internal page that accepts saved inputs:

```text
tests/fixtures/vision/*.jpg
tests/fixtures/audio/*.wav
tests/fixtures/text/*.json
```

For every example, store:

- expected label or accepted labels;
- model output;
- all probabilities;
- confidence;
- latency;
- model version;
- input-quality values.

## Vision test set

Start with at least:

- 20-50 examples per emotion;
- different lighting;
- different head positions;
- neutral expressions;
- glasses and facial hair if relevant;
- examples from the actual demo camera.

## Audio test set

Include:

- clean speech;
- background noise;
- silence;
- quiet speech;
- loud speech;
- several speakers;
- natural speech, not only acted emotion.

## Text test set

Include:

- clear emotional statements;
- neutral statements;
- mixed emotions;
- sarcasm;
- short phrases;
- transcription errors;
- speech about another person.

## Reports to produce

For each modality:

- confusion matrix;
- per-class precision and recall;
- macro F1;
- calibration plot;
- latency percentiles;
- failure examples.

## Decision gate

```text
Does a modality pass its minimum quality target?
            |
       +----+----+
       |         |
      YES        NO
       |         |
       v         v
Use it in     Keep it out of
fusion        production fusion
```

## Exit condition

Every modality has a baseline report. The team knows which model is weak and for which classes.

---

# Phase 5: Fix and stabilize vision

## Why vision should be handled first

Vision is the fastest modality to observe and debug. The current complaint is also directly visible: a sad expression is sometimes predicted as happy or angry.

## Implementation path

### Step 5.1: Verify label order

Confirm that the class order used during training exactly matches inference:

```text
angry, disgusted, fearful, happy, neutral, sad, surprised
```

Save the label mapping inside the checkpoint metadata so it cannot silently drift.

### Step 5.2: Verify preprocessing

Check:

- BGR to RGB conversion;
- crop coordinates;
- resize behavior;
- normalization values;
- whether training and inference transforms match;
- whether grayscale FER2013 data and RGB webcam data create a domain gap.

### Step 5.3: Add face alignment and quality gates

Do not classify frames when:

- the face is too small;
- most of the face is outside the frame;
- the frame is badly blurred;
- lighting is too dark or too bright;
- detection confidence is low.

Return `insufficient_signal` instead of an emotion.

### Step 5.4: Add temporal smoothing

Use an exponential moving average over probabilities:

```text
smoothed = alpha * previous + (1 - alpha) * current
```

Start with an `alpha` around 0.7-0.9 and tune it using recorded webcam sessions.

Only change the displayed emotion when:

- confidence is above the minimum;
- the new class remains dominant for several updates; or
- it exceeds the old class by a meaningful margin.

### Step 5.5: Fine-tune on target-domain data

After preprocessing is proven, collect consented webcam examples and fine-tune the model. Do not retrain before checking the crop and label order, because training cannot correct a broken inference path.

## Model alternatives

### Keep EfficientNet-B0

Good when speed is the main concern. Improve data, calibration, smoothing, and preprocessing.

### Replace with a stronger expression model

Good when accuracy is more important than model size. Benchmark before adopting it.

### Use facial action units instead of direct emotion labels

Detect visible facial movements first, then infer a broad expression state. This can be more explainable but requires a larger product and modeling change.

## Exit condition

A controlled webcam evaluation shows stable output, known confusion cases, and acceptable latency. The UI shows uncertain when the model does not have enough evidence.

---

# Phase 6: Fix audio and text as one speech pipeline

## Why they should be fixed together

Audio emotion and text emotion come from the same microphone signal. They must agree on segmentation and timestamps even though they use different models.

## Desired speech flow

```text
WebRTC audio frames
        |
        v
Resample and normalize to 16 kHz mono
        |
        v
Voice activity detection
        |
        v
Speech segment with start/end timestamp
        |
        +--------------------------+
        |                          |
        v                          v
Audio emotion model          Whisper transcription
        |                          |
        |                          v
        |                    Text emotion model
        |                          |
        +-------------+------------+
                      |
                      v
          Timestamp-aligned results
```

## Audio implementation path

### Step 6.1: Replace the incomplete checkpoint

Choose one:

- train the intended eight-class RAVDESS model and save complete weights;
- use a public checkpoint with a compatible label set;
- temporarily support only the labels the fallback actually knows.

Do not map unknown source labels into neutral without recording that information was lost.

### Step 6.2: Use speech segments instead of repeated full rolling windows

The current three-second rolling buffer is repeatedly analyzed. This creates duplicate work and can mix old and new speech.

Use VAD-created segments with controlled minimum and maximum length.

### Step 6.3: Add audio-quality gating

If the segment is silence, too short, clipped, or too noisy, return `insufficient_signal`.

## Text implementation path

### Step 6.4: Show the transcript

The user and developer need to see what Whisper heard. A wrong transcript can fully explain a wrong text emotion.

### Step 6.5: Choose the text contract

Choose one of two clear designs:

```text
Design A: One dominant emotion + calibrated probabilities
Design B: Multiple possible emotions + independent scores
```

If the fusion model expects probabilities that sum to one, Design A is simpler. If mixed emotions are important, use Design B and retrain fusion for that contract.

### Step 6.6: Add transcript-quality handling

For short, uncertain, or empty transcripts, text should be unavailable rather than neutral.

## Exit condition

Audio and text results share the same speech-segment ID and timestamps. The dashboard can explain exactly which spoken segment produced each result.

---

# Phase 7: Make the pipeline feel real-time

## The main principle

The camera preview, vision output, speech output, fusion output, and agent response operate at different speeds. Do not force them to look like one instant event.

## Use fast and slow paths

```text
FAST PATH
Camera -> face detection -> vision result -> UI
Target: several updates per second

SLOW PATH
Speech segment -> audio emotion + Whisper -> text emotion -> fusion -> agent
Target: update after meaningful speech is available
```

## Implementation path

### Step 7.1: Control vision workload

- Keep the camera preview at the browser's natural FPS.
- Run face emotion inference at a controlled rate such as 8-15 FPS.
- Resize frames before face detection when possible.
- Keep a queue size of one so stale frames are dropped.

### Step 7.2: Avoid unnecessary repeated model work

- Do not transcribe the same rolling audio every second.
- Do not run audio inference on silence.
- Do not recompute fusion when no modality has changed.
- Do not call the LLM if the decision and context have not materially changed.

### Step 7.3: Use the correct device

At startup, test actual inference on CPU, MPS, or CUDA rather than only checking availability. Some operations may be slower or unsupported on MPS and require a CPU fallback.

### Step 7.4: Consider model optimization after measurement

Possible options:

- mixed precision where supported;
- Torch compile after compatibility testing;
- ONNX Runtime;
- Core ML for Apple devices;
- quantized Whisper or faster-whisper;
- smaller or distilled classifiers.

Do not apply all optimizations at once. Benchmark each change and verify that accuracy does not drop unexpectedly.

## Exit condition

Performance meets the Phase 0 targets on the selected demo hardware, and all displayed latency numbers are real measurements.

---

# Phase 8: Add stable output and uncertainty

## Desired user behavior

The system should not always return an emotion. Sometimes the correct result is:

```text
No face detected
Image quality too low
No speech detected
Transcript unavailable
Emotion uncertain
Waiting for enough evidence
```

## Implementation path

### Step 8.1: Define result status

Every modality should return a shared contract:

```json
{
  "status": "ready | insufficient_signal | loading | error | stale",
  "dominant": "sad",
  "confidence": 0.61,
  "probabilities": {},
  "quality": 0.82,
  "timestamp": "...",
  "model_version": "..."
}
```

### Step 8.2: Calibrate confidence

Use held-out target-domain data and apply temperature scaling or another calibration method. Choose confidence thresholds from evaluation results, not from visual preference.

### Step 8.3: Add top-two margin rules

If the top two emotions are close, show a mixed or uncertain state instead of confidently selecting one.

Example:

```text
sad 0.37, angry 0.35 -> uncertain: sad/angry
sad 0.71, angry 0.12 -> sad
```

### Step 8.4: Keep timestamps and freshness

Do not fuse a current face result with a transcript from many seconds earlier without clearly marking it stale.

## Exit condition

The application can decline to make a prediction, and this behavior is covered by tests.

---

# Phase 9: Rebuild fusion around reliability

## Why fusion comes after modality fixes

Fusion cannot repair unknown or unreliable inputs unless it knows they are unreliable. First, each modality must provide quality, confidence, availability, and timestamps.

## Short-term solution

Use reliability-weighted fusion before retraining a complex model.

```text
effective weight = base modality weight
                 x input quality
                 x calibrated confidence
                 x freshness
```

If a modality is unavailable, remove it and normalize the remaining weights.

Example:

```text
Vision: quality 0.90, confidence 0.70, fresh
Audio:  quality 0.20, confidence 0.55, noisy
Text:   unavailable

Result: rely mostly on vision; do not treat audio/text as neutral evidence.
```

## Medium-term solution

Train a new fusion model whose input includes:

- modality probabilities;
- modality confidence;
- quality values;
- availability mask;
- age of each result;
- possibly recent temporal context.

## Long-term solution

Collect synchronized multimodal sessions and train/evaluate the fusion model on real aligned examples.

## Important rule

Uniform probabilities must mean “uncertain distribution,” not “the modality observed neutral.” Availability should be represented separately.

## Exit condition

Disabling or degrading one modality does not create a false neutral signal or destroy otherwise good output.

---

# Phase 10: Make incongruence responsible and explainable

## Rename the concept first

Use `cross-modal disagreement` as the measured value. Treat emotional masking as only one possible interpretation.

## Implementation path

### Step 10.1: Calculate disagreement only from valid modalities

Do not compare:

- missing inputs;
- stale inputs;
- low-quality inputs;
- unsupported fallback labels;
- silence or no-face results.

### Step 10.2: Add a reason summary

Display:

```text
High cross-modal disagreement

Face: sad, good signal
Voice: angry, medium signal
Text: unavailable

Interpretation: face and voice disagree. This does not prove hidden distress.
```

### Step 10.3: Require stable repeated evidence

Do not react to one disagreement sample. Require a sustained condition over a meaningful time window.

### Step 10.4: Validate thresholds

The values `0.3` and `0.7` must be chosen from evaluation results. They should not remain fixed only because they look reasonable.

## Exit condition

The UI never presents cross-modal disagreement as a confirmed mental or emotional state.

---

# Phase 11: Put safety gates around the WellnessAgent

## Correct role of the agent

The agent should respond to verified structured signals. It should not be used to hide weak model quality behind polished language.

## Recommended flow

```text
Modality results
      |
      v
Quality and confidence gate
      |
      +------------------------+
      |                        |
  insufficient             sufficient
      |                        |
      v                        v
Ask user for clearer       Deterministic routing
input / remain idle              |
                                v
                    Low-risk response generation
                                |
                                v
                       Safety/output validation
```

## Implementation path

### Step 11.1: Keep routing deterministic

Confidence gates, cooldowns, escalation rules, and maximum intervention counts should be normal tested code.

### Step 11.2: Use the LLM only for wording

The LLM may personalize a breathing exercise or supportive response. It should not independently decide that a user is in crisis based on uncertain emotion predictions.

### Step 11.3: Add intervention cooldowns

Only send a new intervention when:

- the emotional state materially changes;
- a configured cooldown has passed; or
- the user asks for help.

### Step 11.4: Separate wellness support from clinical claims

Use wording such as:

```text
“The signals appear mixed. Would you like a short grounding exercise?”
```

Avoid wording such as:

```text
“You are masking distress.”
```

### Step 11.5: Test failure behavior

When Groq is unavailable, the application should use safe predefined responses and remain usable.

## Exit condition

No low-confidence, missing, or stale result can directly trigger a strong intervention or crisis claim.

---

# Phase 12: Fix persistence and the API contract

## Session persistence

Use one session model across the dashboard, agent, Redis, and API.

Each stored frame should include:

- session ID;
- timestamp;
- modality outputs;
- model versions;
- quality values;
- fusion output;
- disagreement result;
- agent action;
- consent and retention metadata where required.

Do not persist face images or raw audio unless the product explicitly needs them and the user has consented.

## API contract

The existing analyze endpoint is text-only. Rename or document it clearly, for example:

```text
POST /api/v1/analyze/text
```

Only add full multimodal upload or streaming endpoints after the local pipeline is reliable.

Possible future structure:

```text
POST /api/v1/sessions
WS   /api/v1/sessions/{id}/stream
POST /api/v1/analyze/text
POST /api/v1/analyze/audio
POST /api/v1/analyze/image
GET  /api/v1/sessions/{id}
```

## Exit condition

Dashboard and API results have honest names, stable schemas, and predictable session storage.

---

# Phase 13: Add production tests and release gates

## Test layers

```text
Unit tests
    -> model contracts, mappings, smoothing, quality gates

Integration tests
    -> checkpoint loading, pipeline communication, agent routing

Offline quality tests
    -> fixed images, audio, transcripts, confusion matrices

Performance tests
    -> latency, FPS, memory, long-running stability

Browser tests
    -> permissions, WebRTC, dashboard updates, mobile layout

Safety tests
    -> low confidence, conflicting inputs, LLM failure, escalation rules
```

## Required release checks

A production demo build should fail its release check when:

- an intended checkpoint is missing;
- a fallback model is active without approval;
- label mappings do not match;
- quality evaluation falls below the agreed target;
- latency exceeds the selected hardware target;
- the UI cannot show input or model readiness;
- the agent can act on unavailable input;
- privacy-sensitive data is stored unexpectedly.

## Exit condition

Every release has a model manifest, evaluation report, performance report, and known-limitations list.

---

# Suggested implementation batches

This is the practical order for pull requests or development batches.

## Batch 1: Truth and visibility

- Fix checkpoint validation.
- Add model metadata.
- Display trained/fallback/simulation status.
- Add device and label-count information.
- Add input and inference timestamps.

**Result:** We know what is running.

## Batch 2: Input diagnostics

- Add camera quality measurements.
- Add face crop inspection in developer mode.
- Add audio level and silence detection.
- Use one microphone input design.
- Display transcripts.

**Result:** We know what the models receive.

## Batch 3: Evaluation tools

- Add saved test fixtures.
- Add per-modality evaluation commands.
- Produce confusion matrices and latency reports.
- Add checkpoint contract tests.

**Result:** We know which modality fails and how.

## Batch 4: Vision reliability

- Verify labels and preprocessing.
- Add quality gates.
- Add probability smoothing and hysteresis.
- Calibrate confidence.
- Fine-tune or replace the model only if evaluation still fails.

**Result:** Face output becomes stable and measurable.

## Batch 5: Speech reliability

- Add VAD and speech segmentation.
- Install or train a compatible audio checkpoint.
- Define the text output contract.
- Align audio and text timestamps.
- Add transcript-quality handling.

**Result:** Voice and text represent the same spoken segment.

## Batch 6: Performance

- Split fast and slow paths.
- Control inference rates.
- Avoid repeated work.
- Optimize only proven bottlenecks.
- Add end-to-end performance tests.

**Result:** The demo feels responsive on target hardware.

## Batch 7: Fusion and disagreement

- Add modality availability, quality, confidence, and freshness.
- Implement reliability-weighted fusion.
- Retrain fusion using the new contract.
- Rename masking output to cross-modal disagreement.
- Validate disagreement thresholds.

**Result:** Bad inputs stop contaminating the final result.

## Batch 8: Agent safety

- Add quality and confidence gates.
- Keep high-risk routing deterministic.
- Add cooldowns and response deduplication.
- Add safe offline responses.
- Test escalation behavior.

**Result:** The agent cannot confidently act on weak evidence.

## Batch 9: Product completion

- Persist sessions correctly.
- Clarify API endpoints.
- Add authentication and privacy controls where needed.
- Add complete integration, browser, and release tests.
- Update README and model cards with measured results.

**Result:** The project is ready for a controlled production-level demo.

---

# What should not be done first

Avoid these shortcuts:

- Do not immediately retrain every model.
- Do not replace Streamlit before measuring the actual bottleneck.
- Do not tune fusion while audio and text checkpoints are incomplete.
- Do not increase model size without measuring latency.
- Do not hide uncertainty by forcing every input into an emotion.
- Do not use the LLM to correct model predictions.
- Do not claim emotional masking from disagreement alone.
- Do not report validation accuracy from one dataset as real webcam accuracy.

---

# Final target architecture

```text
                         +-----------------------+
                         | Model Registry        |
                         | versions + mappings   |
                         +-----------+-----------+
                                     |
                                     v
+----------------+       +-----------------------+
| Browser Camera |------>| Video Input Adapter   |
+----------------+       | quality + timestamps  |
                         +-----------+-----------+
                                     |
                                     v
                         +-----------------------+
                         | Vision Inference      |
                         | calibrated + smoothed |
                         +-----------+-----------+
                                     |
                                     |
+----------------+       +-----------v-----------+
| Browser Mic    |------>| Audio Input Adapter   |
+----------------+       | resample + VAD        |
                         +-----+-------------+---+
                               |             |
                               v             v
                     +-------------+   +-------------+
                     | Audio Model |   | Whisper STT |
                     +------+------+   +------+------+ 
                            |                 |
                            |                 v
                            |          +-------------+
                            |          | Text Model  |
                            |          +------+------+ 
                            |                 |
                            +--------+--------+
                                     |
                                     v
                         +-----------------------+
                         | Result Synchronizer   |
                         | availability + age    |
                         +-----------+-----------+
                                     |
                                     v
                         +-----------------------+
                         | Reliability Fusion    |
                         | confidence + quality  |
                         +-----------+-----------+
                                     |
                         +-----------+-----------+
                         |                       |
                         v                       v
              +--------------------+   +--------------------+
              | Dashboard          |   | Safe Agent Router  |
              | status + timeline  |   | deterministic gate |
              +--------------------+   +---------+----------+
                                                |
                                                v
                                      +--------------------+
                                      | LLM Response       |
                                      | low-risk wording   |
                                      +--------------------+
```

---

# Definition of done

TriFusion is ready for a serious controlled demo when all of the following are true:

- Every loaded model and version is visible.
- No incomplete model silently becomes a production input.
- Camera and microphone quality are measured.
- Each modality has a repeatable offline evaluation report.
- Vision output is temporally stable.
- Audio and text use timestamp-aligned speech segments.
- Capture FPS, inference FPS, and end-to-end latency are measured separately.
- Missing input is represented as missing, not neutral.
- Fusion uses confidence, quality, availability, and freshness.
- Cross-modal disagreement is not presented as proof of hidden emotion.
- The agent cannot react strongly to low-confidence data.
- Session history survives normal navigation and behaves as documented.
- API endpoints accurately describe whether they are text-only or multimodal.
- Production tests cover accuracy, latency, browser behavior, failure handling, and safety.
- README and model cards show measured results from the current released models.

## The first action to take

Start with **Batch 1: Truth and visibility**.

Do not begin with retraining. First fix checkpoint validation and add a runtime model-status report. Once the dashboard proves exactly what is loaded and where every result came from, continue to input diagnostics and isolated evaluation.

That gives the team a reliable base. Every later model, performance, fusion, and agent improvement can then be measured instead of guessed.
