# Fake-webcam end-to-end rig

Proves, in the installed Google Chrome with a fake camera and microphone, that the live face path of
`frontend/` is really live (frame rate, inference rate, lag, main-thread stalls) and that its predictions are
right (accuracy against labelled FER2013 faces), with numbers. No test framework: one Python fixture
generator, one Node runner, one stub page.

| file | what it does |
|---|---|
| `make_fixtures.py` | builds labelled fake-camera clips, a manifest, a classify set and a test tone from FER2013 test images |
| `run_live_e2e.mjs` | serves the app (or takes `--url`), drives Chrome via puppeteer-core, collects and scores, writes reports |
| `stub/` | minimal page with the same debug contract; its "classifier" reads the marker, so a correct rig scores ~100% on it |

Fixtures, reports and Chrome profiles go to the scratch folder (`TRIFUSION_E2E_OUT` / `--out`, `--fixtures`,
`--reports`), never into the repo. FER2013 images are copied only there and served to the page under
`/__e2e/fixtures/`. `make_fixtures.py` refuses an output folder inside the repo.

## Setup

```sh
cd e2e
npm ci                                   # puppeteer-core 26.0.0 only; it uses the installed Chrome, downloads none
../venv/bin/python make_fixtures.py      # full: 12 faces per class (84 x 1.5 s = 126 s, ~69 MB), 40 per class for classify
../venv/bin/python make_fixtures.py --quick --out <dir>   # 3 per class (31.5 s), 10 per class for classify
```

For the browser-vs-Python parity numbers, `onnxruntime` must be importable when generating fixtures
(e.g. `PYTHONPATH=<dir with onnxruntime>`); without it the classify set is written without reference probabilities.

## Run

```sh
node run_live_e2e.mjs --stub                         # 1. prove the rig: stub page, ~100% expected
node run_live_e2e.mjs                                # 2. live mode against ../frontend (default)
node run_live_e2e.mjs --mode=classify                # browser preprocessing + onnxruntime-web on plain test images
node run_live_e2e.mjs --mode=denied                  # camera permission denied -> error state and message
node run_live_e2e.mjs --mode=all                     # live + classify + denied
node run_live_e2e.mjs --video=clip.mjpeg --audio=clip.wav   # any clip; labelled if clip.json sits next to it
node run_live_e2e.mjs --url=http://127.0.0.1:8000    # an already running server instead of the built-in one
```

Exit code is 1 when any threshold fails. Every run prints a markdown report and writes
`<reports>/<stub|app>-<mode>-<timestamp>.{json,md}` (JSON has everything, including wrong images and their sources).

Options (also as `E2E_<NAME>` environment variables): `--dir` (folder to serve, default `../frontend`),
`--path` (default `/?debug=1&autostart=1#/live`), `--fixtures`, `--reports`, `--seconds` (default: one clip loop + 3 s),
`--guard-ms=400`, `--classify-n=40`, `--ready-timeout=90`, `--keep-alive=false`, `--headful`, `--chrome=<binary>`.
Thresholds: `--min-fps=24 --min-ips=4 --min-detect=0.6 --min-acc=0.55 --min-classify-acc=0.6 --max-page-errors=0`.

## How it works

**Debug contract.** The page must expose `window.__trifusion` when the URL has `debug=1` (see the task contract in
`frontend/js/debug.js`): `face.status`, `face.log` (entries with `t`, `capturedAt`, `faceDetected`, `box`, `raw`,
`smoothed`, `quality`, `inferMs`, `detectMs`), `face.classify(source)`, and `session.phase/error`.
`autostart=1` opens the camera without a click.

**Fixture clip.** 640x480 MJPEG. Each FER2013 test face (48x48 grey) is upscaled to 260 px, centred, and
surrounded by a mirrored continuation of itself that fades to the image's mean grey within 39 px (`--context=reflect`;
`flat` and `replicate` are alternatives). A column of 16 black/white 20 px squares at x=8, y=80 encodes the image
index (`1 0 | 10 data bits | 2 parity bits | 0 1`), so the runner knows which face is on screen at any moment no
matter where the looping fake camera started. Faces are pre-filtered with the same BlazeFace model in Python
(Tasks API, IMAGE mode, min confidence 0.5, box centre on the face, size ratio 0.5-1.6); per-class hit rates
are in the manifest. Classes are interleaved (angry, disgusted, ... surprised, angry, ...), N per class.

**Runner, live mode.** Before any app code runs it injects: a `longtask` PerformanceObserver, a
`requestAnimationFrame` interval recorder, a 100 ms sampler that decodes the marker from the page's own `<video>`
through a small canvas (CSS mirroring does not matter: `drawImage` reads unmirrored pixels) and records
`session.phase`/`face.status`, a `requestVideoFrameCallback` counter on that video, `getVideoPlaybackQuality`
snapshots, and a second unrendered camera stream (see "keep-alive" below). It waits for `face.status === 'running'`,
then drains `face.log` every 250 ms for the clip duration. When the app ends its 45 s session and moves to
`#/results/...`, the runner sets `#/live` again (counted as `restarts`).

**Keep-alive stream.** Chrome's fake device restarts the file from frame 0 every time the camera is reopened
(measured), so app restarts would replay only the first ~45 s of a long clip. Holding one extra stream open keeps
the device running and the clip continues. Measured on the stub with 20 s sessions and the quick clip:
coverage 21/21 with keep-alive, 14/21 with `--keep-alive=false`.

## What each number means

| number | meaning | how to read a failure |
|---|---|---|
| ready | navigation -> `face.status === 'running'` (model download + init) | > 10 s locally: something is downloaded from the CDN or compiled twice |
| live seconds / restarts | 100 ms samples with `phase=live` and `status=running`; app sessions restarted by the runner | restarts are expected every ~45 s |
| detector hit rate (all entries) | share of log entries with `faceDetected` | low on FER composites: crop/scale or detector config broken |
| detector hit rate on matched images | same, only for entries matched to a known image (entries / images detected in >= 50% of their entries) | threshold `--min-detect` |
| coverage | images seen on screen / with at least one usable inference / total | < 90%: run too short, restarts rewinding the clip, or inference too slow |
| per-image majority-vote accuracy | per image, the most frequent argmax of `raw` over its fresh inferences, vs the label | threshold `--min-acc`; compare with classify mode to split detector/crop loss from model loss |
| per-inference accuracy | every matched fresh inference counted on its own | |
| Python app-crop reference | accuracy of the same model in Python on the same decoded JPEG frames, using the Python BlazeFace box and the app's crop rule (max side + 10% padding, area resize to 224, grey), and its agreement with the browser's per-image vote | high agreement + low accuracy = the crop/composite is hard, not a browser bug; low agreement = the browser path differs from the intended preprocessing or the rig's time sync is off |
| sad -> happy | share of sad images voted happy | the owner's complaint; training-style baseline is 3.8% (per frame) |
| inferences dropped within 400 ms | fresh inferences whose `capturedAt` is within `--guard-ms` of a marker change | they cannot be attributed safely |
| inference rate | fresh inferences per live second. "Fresh" = entries with `inferred: true` if the page sets that flag (the stub does); otherwise an entry whose `capturedAt` repeats an earlier entry's (the app logs a detection entry for a frame and later the inference entry for the same frame); otherwise `raw` differs from the previous entry's. The last rule undercounts on static fixture frames, whose consecutive inferences are bit-identical. The report names the rule used | threshold `--min-ips` |
| inferMs / detectMs p50/p95 | as reported by the app | |
| lag | `t - capturedAt` of fresh inferences: frame grab -> result available | p95 > 300 ms feels laggy |
| preview fps p5/median/min | `requestVideoFrameCallback` callbacks per 1 s window, windows fully inside a live session | threshold `--min-fps`; the fake camera delivers 30 fps |
| dropped video frames | `getVideoPlaybackQuality` deltas | |
| long tasks | main-thread tasks > 50 ms during the run: count, total, longest | inference or detection blocking the main thread |
| rAF interval | gaps between animation frames (16.7 ms at 60 Hz); gaps > 50 ms are visible stutter | |
| label switches / top-label share / label share | raw argmax changes per minute, the share of the most common label and of each label; for unlabelled clips these are the stability measures | flicker on a steady face; one label dominating everything |
| fake microphone peak RMS | peak RMS of the fake microphone, read from the rig's own keep-alive stream | `no audio track` or ~0: the WAV was not delivered |
| JS heap | `JSHeapUsedSize` via CDP at start and end of the measured window | steady growth over minutes = leak |
| errors | page errors (uncaught), console errors/warnings, failed requests. `/api/*` 404s (the built-in server has no backend, so the app runs face-only), `favicon.ico`, MediaPipe telemetry blocked by CSP and MediaPipe's own `INFO:`/`W1203 ...` log lines printed through console.error are counted as expected noise | threshold `--max-page-errors` |

**Classify mode** loads `<path without autostart>` and feeds N test images per class (as `ImageBitmap`s fetched from
`/__e2e/fixtures/classify/`) to `face.classify`. It reports accuracy, macro-F1, recall, confusion, sad->happy and
ms/image, and when the fixtures carry Python reference probabilities (onnxruntime CPU on the same
`frontend/models/face_emotion.onnx`, PIL bilinear 224 like training), the argmax agreement and mean |dp| between
browser and Python. Training-style accuracy on the full test set is 0.679; on the default 280-image sample the
Python reference also scores 0.679. A large browser/Python gap means preprocessing differs (resize filter, colour,
normalisation, channel order).

For `--stub`, classify mode is skipped (the stub's `classify()` returns uniform probabilities).

**Unlabelled clips** (`--video` without a `<clip>.json` manifest carrying the marker) report detector hit rate,
inference rate, lag, fps, long tasks and label stability/share only: the fake device starts at an unknown offset,
so per-time labels cannot be matched without a burned-in marker.

**Denied mode** launches Chrome without `--use-fake-ui-for-media-stream` and with camera and microphone
denied for the origin (CDP `Browser.setPermission`), then requires `session.phase === 'error'`,
`session.error === 'denied'` and a visible element containing "Camera is blocked".

## Chrome fake-capture formats (measured on Chrome 158, macOS)

| file | result |
|---|---|
| `.y4m` 4:2:0 (`C420jpeg`, `C420mpeg2`, ffmpeg `yuv420p`) | works; plays at the header frame rate (30, 10, 30000:1001 tested) and loops; 460 KB per 640x480 frame |
| `.y4m` 4:2:2 / 4:4:4 | video capture service crashes, `getUserMedia` -> `NotFoundError` |
| `.mjpeg` concatenated baseline JPEGs (OpenCV, 4:2:0/4:2:2/4:4:4 sampling, greyscale) | works; fixed 30 fps; loops; ~15 KB per frame at quality 90 |
| `.mjpeg` from ffmpeg with `yuvj422p`/`yuvj444p` | opens but decodes as solid green frames; `yuvj420p` is fine |
| `.mjpeg` progressive JPEG | `NotFoundError` |
| `.mjpg`, `.mp4`, missing file | "Unsupported file format" / `NotFoundError` |
| `--use-file-for-fake-audio-capture=*.wav` | on macOS needs `--disable-features=AudioServiceSandbox` (the runner adds it), otherwise "Failed to read ..." and silence. Then 16-bit and float32 WAV at 16/44.1/48 kHz, mono or stereo, all play and loop (delivered as 44.1 kHz stereo); `.mp3` -> "WAV data could be read but is not valid"; a missing file silently falls back to Chrome's built-in beep |

The fake device reports the file's size (640x480) whatever the page asks for (`ideal 1280x720` included), and
reopening the camera restarts the file from frame 0 unless another stream keeps the device open.

## Interpreting failures

- `no window.__trifusion after 15 s`: the page did not load (look at the page errors, e.g. a syntax error in a
  module) or `debug=1` is not honoured.
- `face.status never became 'running'`: models failed to load (look at failed requests and console errors).
- High detection but low accuracy: crop or preprocessing; run `--mode=classify` to check the model path alone.
- Classify accuracy fine but live accuracy low: detector box, crop padding or frame handling in the live path.
- Preview fps low with long tasks present: work on the main thread (detection runs there; inference should be in
  the worker).
- The stub must stay at ~100% accuracy and coverage. If it does not, the rig (sync, guard, sampling) is broken,
  not the app.
