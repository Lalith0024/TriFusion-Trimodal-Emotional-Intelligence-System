# TriFusion frontend ↔ backend contract

Implemented in `js/api.js` (`HttpBackend`). Same origin, prefix `/api/v1`, JSON unless stated.
No cookies or tokens are needed; requests use `credentials: same-origin` and `cache: no-store`.
The eight unified emotions are `neutral, happy, sad, angry, fearful, surprised, disgusted, calm`.

The frontend validates every response: unknown emotions become `null`, numbers are clamped to 0–1,
strings are truncated (message 600, trace 12 × 240, transcript 500, reason 40) and all text is rendered
with `textContent`. Any non-2xx status, timeout or invalid JSON is an error.

## GET /api/v1/health  (timeout 2.5 s)

```json
{ "status": "ok", "models": { "vision": "browser", "audio": "ready", "text": "ready", "agent": "ready" } }
```

Only `status == "ok"` is checked. If this fails the session runs **face-only** (no mic prompt,
Voice/Words show "Server offline — face-only mode") and no other endpoint is called.

## POST /api/v1/sessions  (no body, timeout 8 s)

```json
{ "session_id": "k3J9x_Qa", "max_seconds": 45 }
```

- `session_id` must match `^[A-Za-z0-9_-]{1,64}$` (it is placed in URL paths). It is never shown or stored.
- `max_seconds` is clamped to 5–120 and sets the countdown.
- **429** → "Demo is busy, try again in a minute, or watch the sample". Any other failure → face-only mode.

## POST /api/v1/sessions/{id}/audio  (timeout 20 s)

Request: raw body, `Content-Type: application/octet-stream`, signed 16-bit little-endian PCM, 16 kHz, mono.
The frontend sends exactly 3 s (96 000 bytes) every 3 s; the server should accept up to 5 s (160 000 bytes).
Clips with RMS < 0.008 are not sent. Requests may overlap if the server is slower than 3 s.

```json
{
  "audio": { "dominant": "sad", "confidence": 0.64, "available": true, "reason": null,
             "probabilities": { "neutral": 0.1, "happy": 0.02, "sad": 0.64, "angry": 0.05, "fearful": 0.08, "surprised": 0.02, "disgusted": 0.03, "calm": 0.06 } },
  "text":  { "transcript": "honestly I'm fine", "dominant": "happy", "confidence": 0.71, "available": true, "reason": null,
             "probabilities": { "neutral": 0.15, "happy": 0.71, "sad": 0.04, "angry": 0.02, "fearful": 0.02, "surprised": 0.03, "disgusted": 0.01, "calm": 0.02 } }
}
```

When `available` is false, `reason` picks the status text: `warming_up` "Warming up", `silence` "Listening",
`no_speech` "No speech heard", `low_confidence` "Not sure yet", `no_microphone`, `server_offline`
(the last two are set by the frontend). Anything else shows "Unavailable". Errors on this endpoint are ignored.

## POST /api/v1/sessions/{id}/tick  (JSON, every 500 ms, timeout 4 s)

Request. `probabilities` is the EMA-smoothed face reading (`calm` is always 0) and is `null` when no face is in view.
`captured_at` is Unix time in seconds. A tick is skipped while the previous one is still in flight.

```json
{ "vision": { "probabilities": { "neutral": 0.03, "happy": 0.73, "sad": 0.02, "angry": 0.02, "fearful": 0.02, "surprised": 0.02, "disgusted": 0.16, "calm": 0 },
              "confidence": 0.73, "quality": 0.84, "face_detected": true, "captured_at": 1796243917.3 } }
```

Response:

```json
{
  "fusion": { "dominant_emotion": "happy", "confidence": 0.6,
              "fused_probabilities": { "neutral": 0.1, "happy": 0.6, "sad": 0.2, "angry": 0.02, "fearful": 0.02, "surprised": 0.02, "disgusted": 0.02, "calm": 0.02 },
              "incongruence_score": 0.74, "incongruence_label": "HIGH DISAGREEMENT",
              "active_modalities": ["vision", "audio", "text"],
              "modality_weights": { "vision": 0.4, "audio": 0.3, "text": 0.3 } },
  "agent":  { "message": "Your words sound brighter than your voice.", "source": "template",
              "trace": ["perceive: face=happy", "assess: incongruence 0.74", "safety gate: passed"], "escalated": false },
  "audio": null,
  "text": null
}
```

- `incongruence_score` is 0–1 or `null` (fewer than two signals). The UI shows agreement = 1 − score:
  Low < 0.3, Mixed 0.3–0.7, High ≥ 0.7. `incongruence_label` is accepted but not displayed.
- `agent.source` is `llm`, `template` or `safety`. An empty `message` keeps the previous one on screen.
- `audio` / `text` have the same shape as in the audio response, or `null` for "no change". When present they
  replace the frontend's current voice/words state.
- Failures: **404/410** ends the session at once; otherwise three failed ticks in a row end it. Either way the
  user gets partial results marked "connection was lost".

## POST /api/v1/sessions/{id}/end  (no body, timeout 4 s)

```json
{ "summary": {} }
```

Fire-and-forget on auto-stop, "End now" and navigation away. The response is ignored: the frontend builds
its own summary from the recorded ticks.

## Mock backend (`MockBackend` in `js/api.js`)

| When | Mode | Behaviour |
| --- | --- | --- |
| "Watch a sample" (`#/live/sample`) | `sample` | Scripted face, voice and words at 3× speed. No camera, no network. |
| `?mock=1` | `sample` | Real camera and face model; voice, words, fusion and agent are scripted. |
| `/health` or `POST /sessions` fails (not 429) | `offline` | Face-only passthrough; `reason: "server_offline"`, `incongruence_score: null`. |

## Query flags

`?mock=1` mock backend · `?selftest=1` runs the model on `models/selftest_*.png`, result in `window.__selftest`
· `?debug=1` exposes `window.__trifusion` (see `js/debug.js`) · `?debug=1&autostart=1` starts the camera session
on `#/live` without the explainer click.
