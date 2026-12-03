import threading
import queue
import time
import numpy as np
import os
import logging
import uuid
from typing import Dict, Optional
from src.pipeline.startup_validator import inspect_checkpoints
from src.pipeline.model_status import ModelStatus
from src.pipeline.result_contract import audio_quality, downmix_audio, to_mono_16k, unavailable_result
from src.pipeline.metrics import PipelineMetrics
from src.pipeline.smoothing import ProbabilitySmoother

logger = logging.getLogger(__name__)

SIMULATION_MODE = os.environ.get("SIMULATION_MODE", "false").lower() in ("true", "1", "t")

# Checkpoint inspection touches the filesystem: do it once, not on every UI poll.
_checkpoint_report = inspect_checkpoints()
_missing_cps = [item for entry in _checkpoint_report.values() for item in entry["missing"]]
for _item in _missing_cps:
    logger.warning("Missing or incomplete model checkpoint requirement: %s", _item)

# Global cap on concurrently running live sessions (they share one CPU).
_live_lock = threading.Lock()
_live_sessions = 0


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def max_live_sessions() -> int:
    return max(1, int(_env_float("MAX_LIVE_SESSIONS", 3)))


class ModelBundle:
    """Heavy models, loaded once per process and shared by every session.

    Each model has a lock because the detectors / Whisper decoder keep
    per-call state and are not safe to run from several sessions at once.
    """

    def __init__(self):
        import torch
        from src.vision.inference import VisionInference
        from src.audio.inference import AudioInference
        from src.text.inference import TextInference
        from src.fusion.inference import FusionInference
        from src.text.transcriber import Transcriber

        torch.set_num_threads(max(1, int(_env_float("TORCH_THREADS", 2))))
        logger.info("Loading models...")
        self.vision_inf = VisionInference(os.getenv("VISION_MODEL_PATH", "models/vision/efficientnet_fer2013.pth"))
        self.audio_inf = AudioInference(os.getenv("AUDIO_MODEL_PATH", "models/audio/wav2vec2_ravdess"))
        self.text_inf = TextInference(os.getenv("TEXT_MODEL_PATH", "models/text/roberta_goemotions"))
        self.fusion_inf = FusionInference(os.getenv("FUSION_MODEL_PATH", "models/fusion/fusion_mlp.pth"))
        self.transcriber = Transcriber(model_size="tiny")
        self.vision_lock = threading.Lock()
        self.audio_lock = threading.Lock()
        self.text_lock = threading.Lock()
        self.statuses = {
            "vision": self.vision_inf.status.to_dict(),
            "audio": self.audio_inf.status.to_dict(),
            "text": self.text_inf.status.to_dict(),
            "fusion": self.fusion_inf.status.to_dict(),
        }
        logger.info("Runtime model status: %s", self.statuses)


class PipelineManager:
    """One live session. Pass a shared ``ModelBundle`` to avoid reloading models."""

    SAMPLE_RATE = 16000          # rate every model consumes
    AUDIO_WINDOW_S = 3.0         # rolling analysis window
    MIN_NEW_AUDIO_S = 1.5        # new audio required before re-running audio/text models

    def __init__(self, models: Optional[ModelBundle] = None):
        self.running = False
        self._stop = threading.Event()
        self._slot_held = False
        self._threads = []
        self._frame_q = queue.Queue(maxsize=1)   # BGR frames → inference
        self._agent_q = queue.Queue(maxsize=1)
        self._result_lock = threading.Lock()
        self._audio_buffer_lock = threading.Lock()
        self._fps_lock = threading.Lock()
        self.metrics = PipelineMetrics()
        self.session_id = None
        self.models = None
        self._reset_session_state()

        if not SIMULATION_MODE:
            self.models = models or ModelBundle()
            self.vision_inf = self.models.vision_inf
            self.audio_inf = self.models.audio_inf
            self.text_inf = self.models.text_inf
            self.fusion_inf = self.models.fusion_inf
            self.transcriber = self.models.transcriber
            self.model_statuses = self.models.statuses
        else:
            self.model_statuses = {
                modality: ModelStatus(
                    modality=modality, requested_source="simulation",
                    loaded_source="synthetic", mode="simulation", label_count=8,
                    device="none", ready=True,
                    warning="Synthetic values; not model inference.",
                ).to_dict()
                for modality in ("vision", "audio", "text", "fusion")
            }

    def _reset_session_state(self):
        self._latest_vision = None
        self._latest_audio = None
        self._latest_text = None
        self._result: Dict = self._empty_result()
        self._modality_revision = {"vision": 0, "audio": 0, "text": 0}
        self._vision_smoother = ProbabilitySmoother(alpha=0.35, switch_margin=0.08)
        self._last_transcribed = ""
        self._last_persisted_at = 0.0
        self._last_input_at = time.monotonic()
        self._fps = 0.0
        self._frame_count = 0
        self._fps_count = 0
        self._fps_tick = time.time()
        self._audio_rate = self.SAMPLE_RATE
        self._audio_buffer = np.zeros(int(self._audio_rate * self.AUDIO_WINDOW_S), dtype=np.float32)
        self._audio_seconds = 0.0    # total audio received this session

    def feed_video_frame(self, frame: np.ndarray):
        """Called by WebRTC video_frame_callback."""
        if not self.running: return
        self._last_input_at = time.monotonic()
        self._put_latest(self._frame_q, frame.copy())
        self.metrics.event("capture")

        now = time.time()
        self._fps_count += 1
        if now - self._fps_tick >= 1.0:
            with self._fps_lock:
                self._fps = round(self._fps_count / (now - self._fps_tick), 1)
                self._frame_count += self._fps_count
            self._fps_count = 0
            self._fps_tick = now

    def feed_audio_chunk(self, waveform: np.ndarray, sample_rate: int = 16000,
                         channels: int = 1, planar: bool = False):
        """Called by WebRTC audio_frame_callback with the frame's raw samples.

        Audio is downmixed here and kept at its native rate; the rolling window
        is resampled to 16 kHz once per inference (see ``_audio_window``), which
        avoids both per-20 ms-chunk filter artefacts and wasted CPU.
        """
        if not self.running: return
        sample_rate = int(sample_rate)
        mono = downmix_audio(waveform, channels, planar)
        if mono.size == 0 or sample_rate <= 0:
            return
        self._last_input_at = time.monotonic()
        with self._audio_buffer_lock:
            if sample_rate != self._audio_rate:
                self._audio_rate = sample_rate
                self._audio_buffer = np.zeros(int(sample_rate * self.AUDIO_WINDOW_S), dtype=np.float32)
            size = self._audio_buffer.size
            if mono.size >= size:
                self._audio_buffer[:] = mono[-size:]
            else:
                self._audio_buffer[:-mono.size] = self._audio_buffer[mono.size:]
                self._audio_buffer[-mono.size:] = mono
            self._audio_seconds += mono.size / sample_rate

    def _audio_window(self):
        """Latest rolling window as 16 kHz mono, plus total seconds received."""
        with self._audio_buffer_lock:
            raw, rate, seconds = self._audio_buffer.copy(), self._audio_rate, self._audio_seconds
        return to_mono_16k(raw, rate, target_rate=self.SAMPLE_RATE), seconds

    def start(self) -> bool:
        """Start the session. Returns False when every live slot is in use."""
        global _live_sessions
        if self.running: return True
        with _live_lock:
            if _live_sessions >= max_live_sessions():
                return False
            _live_sessions += 1
            self._slot_held = True
        self.session_id = uuid.uuid4().hex
        self._reset_session_state()
        for q in (self._frame_q, self._agent_q):
            try: q.get_nowait()
            except queue.Empty: pass
        self._stop = stop = threading.Event()
        self.running = True

        loops = ([("sim", self._simulate_loop)] if SIMULATION_MODE else
                 [("vision", self._vision_loop), ("audio", self._audio_loop), ("text", self._text_loop),
                  ("fusion", self._fusion_loop), ("agent", self._agent_loop)])
        self._threads = [threading.Thread(target=fn, args=(stop,), daemon=True, name=f"trifusion-{name}")
                         for name, fn in loops]
        for thread in self._threads:
            thread.start()
        logger.info("Pipeline started.")
        return True

    def stop(self):
        self._release()
        self._put_latest(self._frame_q, None)
        self._put_latest(self._agent_q, None)
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=2)
        self._threads = []

    def _release(self):
        """Signal the loops to exit and free this session's live slot (idempotent)."""
        global _live_sessions
        self.running = False
        self._stop.set()
        with _live_lock:
            if self._slot_held:
                self._slot_held = False
                _live_sessions = max(0, _live_sessions - 1)

    def _idle_timed_out(self) -> bool:
        """True once the browser stopped sending media (tab closed, network drop)."""
        if time.monotonic() - self._last_input_at <= _env_float("LIVE_IDLE_TIMEOUT_S", 20):
            return False
        logger.info("Live session idle; releasing its slot.")
        self._release()
        return True

    def _publish(self, name: str, result: dict):
        with self._result_lock:
            setattr(self, f"_latest_{name}", result)
            self._result[name] = result
            self._modality_revision[name] += 1

    def _vision_loop(self, stop: threading.Event):
        minimum_interval = 1.0 / _env_float("VISION_INFERENCE_FPS", 10)
        last_inference_at = 0.0
        while not stop.is_set():
            try:
                # Sleep first, then take the freshest frame from the size-1 queue.
                remaining = minimum_interval - (time.monotonic() - last_inference_at)
                if remaining > 0 and stop.wait(remaining):
                    break
                frame = self._frame_q.get(timeout=0.5)
                if frame is None: break
                last_inference_at = time.monotonic()
                with self.models.vision_lock:
                    raw = self.vision_inf.predict(frame)
                v_res = self._vision_smoother.apply(raw)
                self.metrics.event("vision", v_res.get("latency_ms"))
                if not v_res.get("available", False):
                    self.metrics.increment(f"vision_{v_res.get('reason', 'unavailable')}")
                self._publish("vision", v_res)
            except queue.Empty:
                pass
            except Exception as e:
                logger.error(f"Vision error: {e}")

    def _next_audio_window(self, stop: threading.Event, processed_seconds: float):
        """Block until MIN_NEW_AUDIO_S of new audio arrived; None when stopping."""
        while not stop.is_set():
            if self._audio_seconds - processed_seconds >= self.MIN_NEW_AUDIO_S:
                return self._audio_window()
            stop.wait(0.1)
        return None

    def _audio_loop(self, stop: threading.Event):
        processed = 0.0
        while (window := self._next_audio_window(stop, processed)) is not None:
            waveform, processed = window
            try:
                with self.models.audio_lock:
                    a_res = self.audio_inf.predict(waveform)
                self.metrics.event("audio", a_res.get("latency_ms"))
                if not a_res.get("available", False):
                    self.metrics.increment(f"audio_{a_res.get('reason', 'unavailable')}")
                self._publish("audio", a_res)
            except Exception as e:
                logger.error(f"Audio error: {e}")

    def _text_loop(self, stop: threading.Event):
        processed = 0.0
        while (window := self._next_audio_window(stop, processed)) is not None:
            waveform, processed = window
            try:
                if audio_quality(waveform)["status"] == "silence":
                    self._publish("text", unavailable_result("silence", text=""))
                    continue
                with self.models.text_lock:
                    transcribed = self.transcriber.transcribe(waveform)
                    if transcribed and transcribed.strip():
                        self._last_transcribed = transcribed
                        t_res = self.text_inf.predict(transcribed)
                        self.metrics.event("text", t_res.get("latency_ms"))
                    else:
                        t_res = unavailable_result("empty_transcript", text="")
                self._publish("text", t_res)
            except Exception as e:
                logger.error(f"Text error: {e}")

    def _fusion_loop(self, stop: threading.Event):
        agent_interval = _env_float("AGENT_MIN_INTERVAL_S", 10)
        change_hold_s = 2.0
        last_agent_at = 0.0          # monotonic time of the last agent dispatch
        agent_emotion = None         # fused emotion the agent last responded to
        held_emotion, held_since = None, 0.0
        last_revision = None
        while not stop.wait(0.02):
            try:
                if self._idle_timed_out():
                    break
                with self._result_lock:
                    v_res = self._latest_vision
                    a_res = self._latest_audio
                    t_res = self._latest_text
                    revision = tuple(self._modality_revision[name] for name in ("vision", "audio", "text"))

                if revision == last_revision or not any((v_res, a_res, t_res)):
                    continue
                last_revision = revision

                missing = unavailable_result("not_received")
                f_res = self.fusion_inf.fuse(v_res or missing, a_res or missing, t_res or missing)
                self.metrics.event("fusion")
                with self._result_lock:
                    self._result["fusion"] = f_res

                now = time.monotonic()
                if f_res.get("available") and now - self._last_persisted_at >= 1.0:
                    self._persist_snapshot(f_res, v_res or missing, a_res or missing, t_res or missing)
                    self._last_persisted_at = now

                if f_res.get("status") != "valid":
                    continue
                emotion = f_res["dominant_emotion"]
                if emotion != held_emotion:
                    held_emotion, held_since = emotion, now
                # Dispatch at most every AGENT_MIN_INTERVAL_S, or sooner when the
                # fused emotion changed and has held steady for change_hold_s.
                changed = emotion != agent_emotion and now - held_since >= change_hold_s
                if now - last_agent_at >= agent_interval or changed:
                    from src.agent.state import EmotionFrame, ModalityResult
                    self._put_latest(self._agent_q, EmotionFrame(
                        dominant_emotion=emotion,
                        confidence=f_res["confidence"],
                        incongruence_score=f_res["incongruence_score"],
                        active_modalities=f_res["active_modalities"],
                        vision=ModalityResult(**self._agent_modality(v_res or missing)),
                        audio=ModalityResult(**self._agent_modality(a_res or missing)),
                        text=ModalityResult(**self._agent_modality(t_res or missing)),
                        user_text=self._last_transcribed,
                    ))
                    last_agent_at, agent_emotion = now, emotion
            except Exception as e:
                logger.error(f"Fusion error: {e}")

    def _agent_loop(self, stop: threading.Event):
        from src.agent.state import AgentState
        agent_state = AgentState()

        while not stop.is_set():
            try:
                ef = self._agent_q.get(timeout=1.0)
                if ef is None: break

                from src.agent.graph import wellness_agent
                agent_state.current_frame = ef
                output = wellness_agent.invoke(agent_state.model_dump())
                agent_state = AgentState(**output)

                with self._result_lock:
                    self._result["agent_response"] = agent_state.agent_response
                    self._result["agent_trace"] = output.get("decision_trace")
                    self._result["agent_source"] = output.get("message_source") or output.get("agent_source")
            except queue.Empty:
                pass
            except Exception as e:
                logger.warning(f"Agent error: {e}")

    def _simulate_loop(self, stop: threading.Event):
        import random
        from config.emotions import UNIFIED_EMOTIONS
        
        self._sim_target = "neutral"
        self._sim_tick = 0
        self._sim_probs = {k: {e: 1.0/len(UNIFIED_EMOTIONS) for e in UNIFIED_EMOTIONS} for k in ["v", "a", "t", "f"]}
        self._sim_resps = ["Take a deep breath.", "You seem calm.", "I'm listening.", "Is everything okay?", "You're doing great."]
        
        while not stop.wait(0.1):
            if self._idle_timed_out():
                break
            self._sim_tick += 1
            if self._sim_tick % 90 == 0: self._sim_target = random.choice(UNIFIED_EMOTIONS)
            
            def smooth(cur, dom, mom=0.97):
                tgt = {e: 0.04 for e in UNIFIED_EMOTIONS}
                tgt[dom] = 0.65
                sm = {e: cur[e]*mom + tgt[e]*(1-mom) for e in UNIFIED_EMOTIONS}
                tot = sum(sm.values())
                return {k: v/tot for k, v in sm.items()}
                
            self._sim_probs["v"] = smooth(self._sim_probs["v"], self._sim_target, 0.97)
            self._sim_probs["a"] = smooth(self._sim_probs["a"], self._sim_target, 0.96)
            self._sim_probs["t"] = smooth(self._sim_probs["t"], self._sim_target, 0.98)
            self._sim_probs["f"] = smooth(self._sim_probs["f"], self._sim_target, 0.95)
            
            def to_res(p):
                dom = max(p, key=p.get)
                return {"dominant": dom, "confidence": p[dom], "probabilities": dict(p),
                        "available": True, "quality": 1.0, "status": "valid",
                        "captured_at": time.time(), "model_reliability": 1.0}
                
            v_dom = max(self._sim_probs["v"], key=self._sim_probs["v"].get)
            a_dom = max(self._sim_probs["a"], key=self._sim_probs["a"].get)
            t_dom = max(self._sim_probs["t"], key=self._sim_probs["t"].get)
            inc = 0.08 if v_dom == a_dom == t_dom else 0.52
            
            with self._result_lock:
                self._result["vision"] = to_res(self._sim_probs["v"])
                self._result["audio"] = to_res(self._sim_probs["a"])
                self._result["text"] = to_res(self._sim_probs["t"])
                self._result["fusion"] = {
                    "dominant_emotion": max(self._sim_probs["f"], key=self._sim_probs["f"].get),
                    "confidence": max(self._sim_probs["f"].values()),
                    "incongruence_score": round(inc + (self._sim_tick % 7) * 0.01, 3),
                    "fused_probabilities": dict(self._sim_probs["f"]),
                    "available": True, "status": "valid",
                    "active_modalities": ["vision", "audio", "text"],
                }
                self._result["fusion"]["disagreement_score"] = self._result["fusion"]["incongruence_score"]
                if self._sim_tick % 120 == 0:
                    self._result["agent_response"] = random.choice(self._sim_resps)
                    self._result["agent_source"] = "simulation"
                snapshot = dict(self._result)

            if self._sim_tick % 10 == 0:
                self._persist_snapshot(snapshot["fusion"], snapshot["vision"], snapshot["audio"], snapshot["text"])

    def get_latest(self) -> dict:
        with self._result_lock:
            result = dict(self._result)
        with self._fps_lock:
            result["fps"] = self._fps
            result["frame_count"] = self._frame_count
        result["simulation_mode"] = SIMULATION_MODE
        result["missing_checkpoints"] = _missing_cps
        result["checkpoint_report"] = _checkpoint_report
        result["model_statuses"] = dict(self.model_statuses)
        result["metrics"] = self.metrics.snapshot()
        result["session_id"] = self.session_id
        return result

    def annotate(self, frame: np.ndarray) -> np.ndarray:
        """Draw the latest face box on a BGR frame (cheap; safe per video frame)."""
        with self._result_lock:
            v_res = self._result.get("vision") or {}
        if self.models and v_res.get("face_detected") and v_res.get("bbox"):
            return self.vision_inf.face_detector.draw_overlay(
                frame, v_res["bbox"], v_res["dominant"], v_res["confidence"])
        return frame

    def _persist_snapshot(self, fusion: dict, vision: dict, audio: dict, text: dict) -> None:
        """Persist derived metadata only; never raw frames, crops, or audio."""
        try:
            from src.utils.redis_client import save_frame
            save_frame(self.session_id, {
                "session_id": self.session_id,
                "timestamp": time.time(),
                "vision": self._safe_modality_snapshot(vision),
                "audio": self._safe_modality_snapshot(audio),
                "text": self._safe_modality_snapshot(text, include_text=True),
                "fusion": {
                    "dominant_emotion": fusion.get("dominant_emotion", "unknown"),
                    "confidence": fusion.get("confidence", 0.0),
                    "probabilities": fusion.get("fused_probabilities", {}),
                    "status": fusion.get("status"),
                    "active_modalities": fusion.get("active_modalities", []),
                    "disagreement_score": fusion.get("disagreement_score"),
                    "modality_weights": fusion.get("modality_weights", {}),
                },
                "model_statuses": self.model_statuses,
            })
        except Exception as exc:
            logger.warning("Session snapshot persistence failed: %s", exc)

    @staticmethod
    def _safe_modality_snapshot(result: dict, include_text: bool = False) -> dict:
        snapshot = {
            "dominant": result.get("dominant", "unknown"),
            "confidence": result.get("confidence", 0.0),
            "probabilities": result.get("probabilities", {}),
            "available": result.get("available", False),
            "quality": result.get("quality", 0.0),
            "status": result.get("status", "unavailable"),
            "reason": result.get("reason"),
            "captured_at": result.get("captured_at"),
            "latency_ms": result.get("latency_ms"),
        }
        if include_text:
            snapshot["text"] = result.get("text", "")
        return snapshot

    @staticmethod
    def _agent_modality(result: dict) -> dict:
        return {
            "dominant": result.get("dominant", "unknown"),
            "confidence": result.get("confidence", 0.0),
            "probabilities": result.get("probabilities", {}),
            "available": result.get("available", False),
            "quality": result.get("quality", 0.0),
            "status": result.get("status", "unavailable"),
        }

    @staticmethod
    def _put_latest(q: queue.Queue, item):
        try: q.put_nowait(item)
        except queue.Full:
            try: q.get_nowait()
            except queue.Empty: pass
            try: q.put_nowait(item)
            except queue.Full: pass

    @staticmethod
    def _empty_result() -> dict:
        from config.emotions import UNIFIED_EMOTIONS
        empty = {e: 0.0 for e in UNIFIED_EMOTIONS}
        return {
            "vision": {"dominant": "unknown", "confidence": 0.0, "probabilities": empty, "available": False, "status": "waiting"},
            "audio": {"dominant": "unknown", "confidence": 0.0, "probabilities": empty, "available": False, "status": "waiting"},
            "text": {"dominant": "unknown", "confidence": 0.0, "probabilities": empty, "available": False, "status": "waiting"},
            "fusion": {"dominant_emotion": "unknown", "confidence": 0.0, "incongruence_score": None, "fused_probabilities": empty, "available": False, "status": "waiting"},
            "agent_response": "Session starting — I'll be right with you.",
            "agent_trace": None,
            "agent_source": None,
            "fps": 0.0,
            "frame_count": 0,
        }
