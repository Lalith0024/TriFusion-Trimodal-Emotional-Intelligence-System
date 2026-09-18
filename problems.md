# TriFusion Diagnostic Report

## Purpose

This document describes what is currently happening in the TriFusion project from a user and engineering point of view. It is a diagnosis, not a code change plan. The goal is to identify the causes of wrong emotion predictions, slow live output, and unclear model readiness before implementation work begins.

The findings are grouped as:

- **Confirmed:** visible directly in the current code or model files.
- **Likely:** strongly suggested by the architecture and current behavior, but needs runtime measurement to prove completely.
- **Product limitation:** the system may be working as designed, but the design cannot provide the accuracy or speed users expect.

---

## 1. The project can run without the intended trained models

### What is happening

The project expects four model resources:

1. Vision checkpoint
2. Audio checkpoint
3. Text checkpoint
4. Fusion checkpoint

The current repository contains a vision checkpoint and a fusion checkpoint. The audio directory contains configuration files but no model weight file. The text model directory does not contain a complete local model checkpoint.

When a local model is missing, the inference classes silently fall back to external Hugging Face models. This allows the dashboard to start, but it creates the appearance that the intended TriFusion models are running when they are not.

### Evidence

- `src/audio/inference.py` falls back to `superb/wav2vec2-base-superb-er`.
- `src/text/inference.py` falls back to `SamLowe/roberta-base-go_emotions`.
- `models/audio/wav2vec2_ravdess` has no model weights.
- `models/text/roberta_goemotions` has no complete model weights.
- `src/pipeline/startup_validator.py` logs missing files but still returns `True, []`.

### User effect

The user may believe they are testing a trained eight-class trimodal system, while audio and text are using different external models and different label sets. This can produce confusing and inconsistent outputs.

### Alternatives

#### Option A: Block live mode until every required checkpoint exists

**How it works:** The application refuses to start live inference when a required checkpoint is missing. It can still offer a clearly labeled demo or simulation mode.

**Pros:**

- Prevents misleading results.
- Makes deployment status clear.
- Easier to debug and reproduce.

**Cons:**

- The application cannot run until all models are prepared.
- Less convenient during early development.

#### Option B: Allow fallbacks, but expose them clearly

**How it works:** Keep fallback behavior, but display the exact model name, checkpoint path, label count, and status for every modality.

**Pros:**

- Useful for development and demos.
- The user can see what is really running.
- No need to stop the whole application.

**Cons:**

- Users may still compare outputs from models that were never trained together.
- Production operators may ignore warnings.

#### Option C: Package tested model artifacts separately

**How it works:** Use a model registry or versioned artifact bundle containing model weights, processor files, configuration, label mapping, and a checksum.

**Pros:**

- Reproducible deployments.
- Easy rollback to a known model version.
- Clear separation between code and large model files.

**Cons:**

- Adds deployment and storage work.
- Requires a model release process.

**Recommended direction:** Option B immediately for diagnosis, followed by Option C for production. Live mode should not claim production readiness when a fallback model is active.

---

## 2. The audio fallback does not match the intended eight-class design

### What is happening

The intended audio output has eight emotions. The fallback model has four main labels: neutral, happy, angry, and sad. The code maps unsupported labels to neutral.

This means audio evidence for fearful, calm, disgusted, or surprised speech can become neutral. The audio vector is technically valid, but its meaning is wrong.

### User effect

The fusion model receives an audio distribution that looks like an eight-class distribution but is actually a four-class prediction with several classes collapsed into neutral. This can pull the final result toward neutral or distort incongruence scores.

### Alternatives

#### Option A: Use a properly fine-tuned eight-class audio model

**Pros:** Correct output shape and label meaning. Works naturally with the existing fusion input.

**Cons:** Requires training, validation, and a complete checkpoint.

#### Option B: Use a foundation audio model with an explicit mapping table

**Pros:** Faster than training from scratch. Can use a strong public checkpoint.

**Cons:** If the source labels do not cover all eight emotions, the mapping remains incomplete. It still needs evaluation on the target use case.

#### Option C: Treat unsupported emotions as unknown instead of neutral

**Pros:** Prevents false certainty. The fusion layer can ignore or down-weight missing audio evidence.

**Cons:** Requires changes to fusion behavior. Results may be less visually decisive because the system will correctly admit uncertainty.

**Recommended direction:** Option A for the intended system. Option C should be used as a safety behavior whenever an incomplete model is loaded.

---

## 3. The text model is being converted from multi-label output into a single distribution

### What is happening

GoEmotions is a fine-grained, multi-label text dataset. The current text inference code uses sigmoid probabilities, maps 28 labels into eight buckets, and then normalizes the values to sum to one.

This creates a single-choice probability distribution from a model that was not trained to make one single choice. Several emotions can be valid at the same time, but normalization forces them to compete.

### User effect

Text may be overconfident or may select a dominant emotion that does not represent the full sentence. Because the transcribed text is later fused with face and audio, this distorted text signal can affect the final result.

### Alternatives

#### Option A: Fine-tune an eight-class single-label text model

**Pros:** Matches the fusion contract directly. Simple interpretation and evaluation.

**Cons:** Loses some of GoEmotions' fine-grained information. Needs a careful remapping and training set.

#### Option B: Keep multi-label text probabilities and change fusion to support them

**Pros:** Preserves more information. Better represents mixed emotions.

**Cons:** Requires a new fusion model and new evaluation rules. More complex to explain to users.

#### Option C: Keep the current mapping but add a low-confidence and mixed-emotion state

**Pros:** Smallest change. Avoids pretending that every sentence has one certain emotion.

**Cons:** Does not remove the underlying mismatch. It only makes the result more honest.

**Recommended direction:** Option A for a simple product contract, or Option B if mixed emotions are a core research goal.

---

## 4. Vision accuracy is limited by the training data, not only by the camera

### What is happening

The vision model uses EfficientNet-B0 trained on FER2013. FER2013 is useful for a baseline, but it contains low-resolution facial images and noisy labels. It does not fully represent real webcam conditions, lighting, camera distance, facial diversity, head pose, glasses, masks, or subtle emotional states.

The model does not directly measure a person's actual internal emotion. It predicts a facial-expression class from the visible face.

### Why a sad face may be called happy or angry

- Sad and neutral facial expressions can look similar.
- Low lighting can remove important facial details.
- A face crop may include too much background or miss part of the face.
- A small expression change can move the prediction between close classes.
- FER2013 labels are not perfectly reliable.
- The model may have learned dataset-specific visual patterns instead of general emotion signals.

### Alternatives

#### Option A: Improve the existing FER2013 pipeline

Add better face alignment, quality checks, stronger augmentation, temporal smoothing, and probability calibration.

**Pros:** Lower cost and keeps the current architecture.

**Cons:** Cannot fully solve the data-domain problem.

#### Option B: Fine-tune with real webcam images from the target environment

Collect consented, labeled examples using the actual cameras, lighting, and user population.

**Pros:** Directly improves the conditions where the product will run.

**Cons:** Labeling emotions is difficult. Privacy and consent requirements are significant.

#### Option C: Use a stronger facial-expression foundation model

Replace or augment the current classifier with a model trained on larger and more varied expression datasets.

**Pros:** May improve generalization and reduce manual training work.

**Cons:** Larger models may be slower. A public model still needs testing on the target camera setup.

**Recommended direction:** Start with Option A for diagnosis and stability, then use Option B for meaningful product accuracy improvements.

---

## 5. The system makes decisions from single frames without enough temporal stability

### What is happening

Vision predictions are produced frame by frame. The UI displays the current dominant class. There is no strong temporal smoothing, hysteresis, or minimum-confidence rule before changing the displayed emotion.

This makes the output jump when the model's top two classes are close.

### User effect

The user can hold the same expression while the label changes between sad, neutral, angry, and happy. This feels incorrect even when the raw probabilities are only slightly changing.

### Alternatives

#### Option A: Moving average of probability vectors

Average the last several predictions before selecting the dominant emotion.

**Pros:** Easy to implement. Reduces visible flicker.

**Cons:** Adds a small delay. Fast emotional changes may appear slower.

#### Option B: Exponential smoothing with a confidence threshold

Give recent predictions more weight and only change the displayed emotion when the new class is clearly stronger.

**Pros:** Good balance between stability and responsiveness.

**Cons:** Requires tuning for each modality.

#### Option C: Use a temporal model

Feed a sequence of face features or probabilities into an LSTM, transformer, or temporal convolution model.

**Pros:** Can learn expression changes over time.

**Cons:** Requires sequence data and more training. Higher complexity and latency.

**Recommended direction:** Option B first. It gives the biggest user-facing improvement for relatively low effort.

---

## 6. The pipeline is near-real-time, not instant real-time

### What is happening

The live pipeline uses different time windows:

- Audio uses a rolling three-second buffer.
- Audio inference runs every 0.5 seconds.
- Whisper text transcription runs every 1 second on the rolling buffer.
- Fusion checks for updated modality results every 0.1 seconds.
- The agent receives a frame approximately every three seconds.
- Streamlit fragments refresh every 0.5 seconds.

The final trimodal output cannot be faster than the slowest input path. In practice, the result may describe audio and speech from a few seconds earlier.

### User effect

The camera preview may look live, but the emotion result feels delayed. The face shown now may not match the audio or text used for the current fused output.

### Alternatives

#### Option A: Keep three-second windows but make the delay visible

Display the analysis timestamp and the age of each modality result.

**Pros:** Honest and simple. Useful for diagnosis.

**Cons:** Does not reduce latency.

#### Option B: Use overlapping shorter windows

Use a shorter audio window, such as one second, and update it frequently.

**Pros:** Lower perceived delay.

**Cons:** Short audio has less emotional information and may be noisy.

#### Option C: Split fast and slow paths

Show a fast vision result immediately, then update audio, text, fusion, and agent results when they are ready.

**Pros:** Better user experience and clearer timing.

**Cons:** The UI must explain that results arrive at different times.

**Recommended direction:** Option C combined with Option A. A production interface should show freshness, not hide it.

---

## 7. The live camera path and the pipeline display buffer are disconnected

### What is happening

`PipelineManager` creates `_display_frame`, and `get_latest()` attempts to return it. However, `feed_video_frame()` places the frame into the inference queue but does not update `_display_frame`.

The WebRTC component may still show its own camera preview, but the pipeline's display and overlay path does not receive the latest frame through this buffer.

### User effect

The camera preview, face overlay, and inference result may not be synchronized. Debugging the camera path becomes difficult because the displayed image is not necessarily the image used by the pipeline.

### Alternatives

#### Option A: Make one component own the preview

Let WebRTC handle display and use the pipeline only for inference results and overlay metadata.

**Pros:** Clear ownership. Less frame copying.

**Cons:** Overlay must be applied inside the WebRTC callback or sent through a separate result channel.

#### Option B: Update the pipeline display buffer on every received frame

Store the latest RGB frame under the display lock.

**Pros:** Small conceptual change. `get_latest()` can return a real frame.

**Cons:** Extra copying and memory synchronization.

#### Option C: Use a dedicated capture service

Separate camera capture, inference, and UI into explicit services or processes.

**Pros:** Better isolation and production scaling.

**Cons:** Much more infrastructure for a local dashboard.

**Recommended direction:** Option A for the current Streamlit application. Use Option C only when deploying multiple users or devices.

---

## 8. The reported FPS is not the same as emotion-analysis FPS

### What is happening

The FPS counter is calculated from frames arriving in `feed_video_frame()`. It measures incoming video frames, not completed vision inferences, fusion updates, or UI redraws.

The UI updates every 0.5 seconds, so it cannot visually refresh at the same rate as a 30 FPS camera feed.

### User effect

The dashboard can show a high FPS number while emotion results update slowly. Alternatively, the camera preview can look smooth while model inference is behind.

### Alternatives

#### Option A: Add separate metrics

Track capture FPS, vision inference FPS, fusion FPS, UI refresh rate, and end-to-end latency.

**Pros:** Makes the real bottleneck obvious.

**Cons:** More instrumentation and UI detail.

#### Option B: Reduce the camera resolution before inference

Use a smaller frame for face detection and keep the original frame only for display.

**Pros:** Usually improves CPU speed significantly.

**Cons:** Very small faces may become harder to detect.

#### Option C: Run vision at a controlled inference rate

For example, process 8-12 frames per second while the camera remains at 30 FPS.

**Pros:** Stable resource usage and predictable latency.

**Cons:** Some frames are intentionally skipped.

**Recommended direction:** Option A first, then Option B or C based on measurements.

---

## 9. Audio capture has two designs, but only one is actually used

### What is happening

`PipelineManager` creates an `AudioRecorder`, but the real live pipeline receives audio through the WebRTC callback and writes it into a separate NumPy buffer. The `AudioRecorder` is not started or used by the live processing loops.

### User effect

The code suggests microphone capture is handled by `sounddevice`, but browser WebRTC is actually the active input path. This can confuse debugging and makes device errors harder to interpret.

### Alternatives

#### Option A: Remove the unused recorder from the live path

Use WebRTC as the only browser-facing input method.

**Pros:** Simpler ownership and fewer device conflicts.

**Cons:** Browser permissions and WebRTC behavior remain important.

#### Option B: Use `AudioRecorder` for a desktop-only application

Use sounddevice directly and remove WebRTC audio input.

**Pros:** Direct device control and easier local audio diagnostics.

**Cons:** Does not work as naturally for browser/cloud deployment.

#### Option C: Keep both behind an explicit input adapter

Define a common audio source interface and select WebRTC or sounddevice by configuration.

**Pros:** Clean support for both deployment modes.

**Cons:** More code and more test cases.

**Recommended direction:** Option C if both desktop and browser deployment are required; otherwise Option A.

---

## 10. The fusion model is trained on synthetic distributions, not synchronized human sessions

### What is happening

The fusion MLP combines three probability vectors, but its training data is synthetic. It learns how artificially generated distributions should be combined. It has not learned from synchronized face, voice, and language samples from real people.

### User effect

High disagreement can be caused by model error, microphone noise, transcription error, or a genuine mismatch between words and expression. The current system treats all disagreement as a possible emotional signal.

The “masking detected” message may therefore be too strong.

### Alternatives

#### Option A: Keep synthetic fusion but describe it as a research/demo score

**Pros:** Honest and keeps the current architecture.

**Cons:** Does not make the fusion clinically or commercially reliable.

#### Option B: Collect a small synchronized multimodal dataset

Record face, voice, text, and labels together under controlled scenarios.

**Pros:** Directly trains the behavior the product needs.

**Cons:** Expensive, slow, and requires consent, privacy controls, and careful labeling.

#### Option C: Use a learned or rule-based reliability-weighted fusion layer

Down-weight a modality when it has poor quality, low confidence, no face, silence, or bad transcription.

**Pros:** Reduces the impact of broken inputs before a larger dataset exists.

**Cons:** Still needs threshold tuning and does not replace real multimodal training.

**Recommended direction:** Option C immediately, then Option B if this is intended to become a serious product.

---

## 11. Incongruence is not the same as emotional masking

### What is happening

The system calculates average symmetric KL divergence between modality distributions. This is a useful disagreement measure, but it does not prove that a person is hiding distress.

Disagreement can happen because:

- the face model is wrong;
- the audio model is incomplete;
- Whisper transcribed the sentence incorrectly;
- the person is expressing mixed emotions;
- the user is speaking about someone else;
- one modality has no usable signal;
- the models were trained on different emotion definitions.

### User effect

The phrase “masking detected” can sound like a medical or psychological conclusion even when the input quality is poor.

### Alternatives

#### Option A: Rename the result to “cross-modal disagreement”

**Pros:** Accurate and safer wording.

**Cons:** Less dramatic for a demo.

#### Option B: Show both disagreement and input quality

For example: “High disagreement; face quality good, audio quality low, transcript uncertain.”

**Pros:** Gives the user a reason instead of a strong conclusion.

**Cons:** Requires quality metrics for every input.

#### Option C: Keep masking as a hypothesis requiring repeated evidence

Only show it after stable disagreement over time and sufficient confidence from every modality.

**Pros:** Reduces false alerts.

**Cons:** Adds delay and more rules.

**Recommended direction:** Option B plus Option C.

---

## 12. The confidence values are not calibrated

### What is happening

The dashboard displays softmax or normalized probabilities as confidence. A value such as 0.80 is presented like an 80% reliable prediction, but neural network probabilities are often overconfident.

The fusion model can also produce a high probability even when its inputs are low quality or from fallback models.

### User effect

Users may trust a wrong prediction because the number looks precise.

### Alternatives

#### Option A: Use a minimum confidence gate

Below a threshold, display “uncertain” instead of a specific emotion.

**Pros:** Simple and user-friendly.

**Cons:** Requires threshold validation and may show uncertainty often.

#### Option B: Calibrate probabilities on a held-out validation set

Use temperature scaling, isotonic regression, or another calibration method.

**Pros:** Confidence becomes more meaningful.

**Cons:** Needs representative validation data for each modality.

#### Option C: Display top-k probabilities instead of only one label

**Pros:** Shows ambiguity honestly.

**Cons:** Less simple for users who want one answer.

**Recommended direction:** Option A immediately and Option B after collecting representative validation data.

---

## 13. The agent can respond to bad upstream data

### What is happening

The WellnessAgent receives the fused result and may call the Groq LLM every few seconds. It does not independently verify whether the face, voice, and text signals are reliable before producing an intervention.

The routing rules use emotion severity and incongruence, but the configured minimum-confidence setting is not used as a strong gate.

### User effect

An incorrect prediction can produce an incorrect breathing exercise, grounding suggestion, or escalation message. LLM wording may sound polished even when the underlying signal is wrong.

### Alternatives

#### Option A: Make the agent rule-based for high-risk routing

Use deterministic conditions for escalation and let the LLM only write low-risk supportive text.

**Pros:** Safer and easier to test.

**Cons:** Less flexible language.

#### Option B: Require confidence and input-quality checks before agent routing

**Pros:** Reduces interventions caused by weak data.

**Cons:** May delay support when the signal is genuinely difficult to detect.

#### Option C: Use a separate safety classifier or review layer

**Pros:** More robust for a serious wellness product.

**Cons:** Extra model, cost, latency, and validation work.

**Recommended direction:** Option A plus Option B. The agent should never turn uncertain model output into a strong psychological claim.

---

## 14. Session history is not a reliable production data flow yet

### What is happening

The live dashboard stores timeline data in Streamlit session state. Redis support exists, but the live pipeline does not clearly persist every generated `EmotionFrame` to Redis. A browser refresh or process restart can lose the session data.

### User effect

The user may expect a previous session to be available but find that history is missing or incomplete.

### Alternatives

#### Option A: Store only local session data

**Pros:** Simple and private.

**Cons:** Data disappears on restart and cannot support multi-user deployment.

#### Option B: Persist completed frames to Redis during the session

**Pros:** Supports history and short-term session recovery.

**Cons:** Requires clear session IDs, serialization rules, expiry, and failure handling.

#### Option C: Store sessions in a database or object store

**Pros:** Better for production reporting and long-term analytics.

**Cons:** More infrastructure and privacy responsibility.

**Recommended direction:** Option B for the current application, with Option C only when retention and reporting requirements are defined.

---

## 15. The REST API is not a full trimodal API

### What is happening

`POST /api/v1/analyze` accepts text only. It fills vision and audio with uniform distributions. This endpoint therefore does not perform full face, voice, and text fusion.

### User effect

An external client may call the API expecting the same result as the dashboard but receive a text-only result with placeholder vision and audio values.

### Alternatives

#### Option A: Clearly name the endpoint as text-only

**Pros:** Accurate and easy to maintain.

**Cons:** Does not provide remote trimodal inference.

#### Option B: Add separate media upload or streaming endpoints

**Pros:** Makes the API capable of real multimodal analysis.

**Cons:** Requires media validation, storage, authentication, concurrency control, and higher infrastructure cost.

#### Option C: Keep media processing at the client and send modality results to the API

**Pros:** Reduces server camera/microphone complexity.

**Cons:** Requires trusted clients and a stable modality-result contract.

**Recommended direction:** Option A now. Design Option B only after the local pipeline is measured and reliable.

---

## 16. The current tests do not prove prediction quality or real-time behavior

### What is happening

The tests mainly check model construction, tensor shapes, probability sums, and routing behavior. They do not test:

- real model checkpoint loading;
- actual webcam frames;
- actual microphone recordings;
- transcription quality;
- label mapping correctness;
- end-to-end latency;
- prediction accuracy on unseen real users;
- behavior when a model is missing;
- behavior under silence, noise, blur, or no face.

### User effect

The code can pass unit tests while still producing incorrect live predictions.

### Alternatives

#### Option A: Add checkpoint and contract tests

Verify model files, label names, output dimensions, device selection, and fallback status.

**Pros:** Finds configuration failures early.

**Cons:** Still does not measure real accuracy.

#### Option B: Add an offline evaluation set

Run every modality and the complete pipeline against fixed test examples.

**Pros:** Gives repeatable quality measurements.

**Cons:** Requires collecting and labeling representative data.

#### Option C: Add latency and live smoke tests

Measure capture-to-result latency, inference FPS, dropped frames, and error recovery.

**Pros:** Directly addresses the slow-demo problem.

**Cons:** Hardware and browser testing are harder to automate.

**Recommended direction:** All three, in that order.

---

## 17. What a production user should see before trusting the result

The dashboard should show, at minimum:

- Which model version is loaded for each modality.
- Whether each model is trained, fallback, or simulation.
- Camera status and face-detection status.
- Microphone status, audio level, and noise status.
- Transcript text and transcript age.
- Age of the latest face, voice, and text predictions.
- Confidence plus an “uncertain” state.
- Whether the result is text-only, bimodal, or trimodal.
- Processing latency and inference FPS separately.
- A neutral statement that disagreement is not proof of hidden distress.

Without these signals, users cannot tell whether a wrong output came from their face, their microphone, the model, the network, or the UI.

---

## Recommended diagnosis order

Before changing model architecture, the following checks should be done in order:

1. Confirm the exact model file loaded for vision, audio, text, and fusion.
2. Confirm whether the application is in live mode or simulation mode.
3. Run each modality separately on saved, known examples.
4. Print raw probability vectors, not only the dominant label.
5. Measure camera input FPS, vision inference FPS, fusion update rate, and end-to-end latency separately.
6. Verify that face crops are correct and that the face is detected consistently.
7. Verify microphone signal level and transcription output.
8. Test the system with one modality at a time disabled.
9. Add temporal smoothing and uncertainty handling.
10. Only then decide whether the main problem is data, model choice, preprocessing, hardware, or UI timing.

## Bottom line

TriFusion is a strong prototype architecture, but the current demo should not yet be treated as a reliable real-time emotion measurement system.

The immediate causes of unreliable output are:

- incomplete local audio and text checkpoints;
- incompatible fallback label spaces;
- FER2013 domain limitations for webcam faces;
- synthetic fusion training;
- lack of temporal smoothing and confidence calibration;
- multi-second audio and transcription windows;
- unclear separation between camera FPS and inference FPS;
- missing model-readiness and input-quality states.

The safest next step is not to guess which model is bad. It is to instrument the pipeline so every result shows its source, age, confidence, quality, and latency. Once those measurements exist, model training, camera handling, and performance work can be prioritized based on evidence.
