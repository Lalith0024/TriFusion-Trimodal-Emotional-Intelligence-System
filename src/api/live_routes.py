"""
src/api/live_routes.py
──────────────────────
HTTP layer of the live-session API. The logic lives in src/live.

  GET  /api/v1/health                 model readiness; always answers at once
  POST /api/v1/sessions               open a session (429 "busy" at the cap)
  POST /api/v1/sessions/{id}/audio    raw little-endian int16 PCM, 16 kHz mono, ≤ 5 s
  POST /api/v1/sessions/{id}/tick     browser face-emotion reading, ~2 per second
  POST /api/v1/sessions/{id}/end      summary, then the session is freed

Wiring into the main app:

    from src.api.live_routes import router as live_router, warm_models
    app.include_router(live_router)     # before the legacy router: both define GET /api/v1/health

    @app.on_event("startup")            # or inside the app's lifespan
    def warm_live_models():
        warm_models()                   # returns at once; /health says "loading" meanwhile

On its own:  uvicorn --factory src.api.live_routes:create_app --port 8000

Sessions and models live in process memory, so serve this with ONE worker.
Error bodies are generic ({"detail": "<code>"}) and never echo the input.
"""

from __future__ import annotations

import threading
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from src.live.config import MAX_AUDIO_BYTES, MAX_TICK_BYTES, SESSION_ID_PATTERN
from src.live.schemas import (
    AudioResponse, EndResponse, HealthResponse, SessionCreated, TickRequest, TickResponse,
)
from src.live.service import LiveService
from src.live.sessions import LiveSession, SessionCapReached

_service: Optional[LiveService] = None
_service_lock = threading.Lock()


def live_service() -> LiveService:
    """The process-wide service, built on first use (settings are read from the env then)."""
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                _service = LiveService()
    return _service


def reset_service() -> None:
    """Drop every session and forget the service (shutdown, tests)."""
    global _service
    with _service_lock:
        service, _service = _service, None
    if service is not None:
        service.shutdown()


def warm_models(block: bool = False) -> None:
    """
    Start loading the server-side models in a background thread (idempotent).
    Call it from a startup hook; /health reports "loading" until they are ready.
    Without it the first session triggers the load. ``block=True`` waits.
    """
    live_service().models.warm(block=block)


# Dependencies are async so they run on the event loop, not in the thread pool.

async def get_service() -> LiveService:
    return live_service()


async def require_session(session_id: str, service: LiveService = Depends(get_service)) -> LiveSession:
    """Unknown, malformed and expired ids are indistinguishable: all 404."""
    session = service.sessions.get(session_id) if SESSION_ID_PATTERN.fullmatch(session_id) else None
    if session is None:
        raise HTTPException(status_code=404, detail="session_not_found")
    return session


async def _no_store(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"     # responses carry transcripts


def _declared_length(request: Request, limit: int) -> Optional[int]:
    """Reject an oversized body from its Content-Length, before reading any of it."""
    header = request.headers.get("content-length")
    if header is None:
        return None
    if not header.isdecimal():
        raise HTTPException(status_code=400, detail="invalid_request")
    declared = int(header)
    if declared > limit:
        raise HTTPException(status_code=413, detail="payload_too_large")
    return declared


async def _read_body(request: Request, limit: int) -> bytes:
    """Read the body, giving up as soon as it exceeds ``limit`` (covers chunked uploads)."""
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise HTTPException(status_code=413, detail="payload_too_large")
        chunks.append(chunk)
    return b"".join(chunks)


_SESSION_ERRORS = {404: {"description": "Unknown or expired session"}}
_PCM_BODY = {"requestBody": {"required": True, "content": {"application/octet-stream": {
    "schema": {"type": "string", "format": "binary"}}}}}
_TICK_BODY = {"requestBody": {"required": True, "content": {"application/json": {"schema": {
    "type": "object", "description": "See src/live/schemas.py: TickRequest"}}}}}

router = APIRouter(prefix="/api/v1", tags=["Live session"], dependencies=[Depends(_no_store)])


@router.get("/health", response_model=HealthResponse)
async def health(service: LiveService = Depends(get_service)) -> dict:
    return service.health()


@router.post("/sessions", response_model=SessionCreated,
             responses={429: {"description": "Every live slot is in use"}})
async def create_session(service: LiveService = Depends(get_service)) -> dict:
    try:
        session = service.create_session()
    except SessionCapReached:
        raise HTTPException(status_code=429, detail="busy") from None
    return {"session_id": session.id, "max_seconds": service.settings.max_seconds}


@router.post("/sessions/{session_id}/audio", response_model=AudioResponse, openapi_extra=_PCM_BODY,
             responses={**_SESSION_ERRORS, 400: {"description": "Empty or odd-length PCM"},
                        413: {"description": "More than 5 s of audio"},
                        429: {"description": "Another clip of this session is being analysed"}})
async def post_audio(request: Request, session: LiveSession = Depends(require_session),
                     service: LiveService = Depends(get_service)) -> dict:
    received_at = time.time()
    declared = _declared_length(request, MAX_AUDIO_BYTES)
    if declared is not None and (declared == 0 or declared % 2):
        raise HTTPException(status_code=400, detail="invalid_audio")
    if not session.begin_audio():
        raise HTTPException(status_code=429, detail="audio_busy")
    try:
        pcm = await _read_body(request, MAX_AUDIO_BYTES)
        if not pcm or len(pcm) % 2:
            raise HTTPException(status_code=400, detail="invalid_audio")
        # Model inference is blocking: keep it off the event loop.
        return await run_in_threadpool(service.process_audio, session, pcm, received_at)
    finally:
        session.end_audio()


@router.post("/sessions/{session_id}/tick", response_model=TickResponse, openapi_extra=_TICK_BODY,
             responses={**_SESSION_ERRORS, 422: {"description": "Invalid reading"},
                        429: {"description": "More than 5 ticks per second"}})
async def post_tick(request: Request, session: LiveSession = Depends(require_session),
                    service: LiveService = Depends(get_service)) -> dict:
    received_at = time.time()             # the client's captured_at is never trusted
    if not session.allow_tick(service.clock()):
        raise HTTPException(status_code=429, detail="rate_limited")
    _declared_length(request, MAX_TICK_BYTES)
    body = await _read_body(request, MAX_TICK_BYTES)
    try:
        payload = TickRequest.model_validate_json(body)
    except ValueError:                    # pydantic's ValidationError; its detail echoes the input
        raise HTTPException(status_code=422, detail="invalid_request") from None
    return service.tick(session, payload.vision, received_at)


@router.post("/sessions/{session_id}/end", response_model=EndResponse, responses=_SESSION_ERRORS)
async def end_session(session: LiveSession = Depends(require_session),
                      service: LiveService = Depends(get_service)) -> dict:
    summary = service.end_session(session)
    if summary is None:
        raise HTTPException(status_code=404, detail="session_not_found")
    return {"summary": summary}


def create_app(*, warm: bool = True, static_dir: Optional[str] = None) -> FastAPI:
    """
    A standalone app with only the live API (tests, local runs, smoke checks).
    ``warm`` starts loading the models at startup; ``static_dir`` optionally
    serves a frontend build at "/".
    """
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if warm:
            warm_models()
        yield
        reset_service()

    app = FastAPI(title="TriFusion Live API", version="1.0.0", lifespan=lifespan)
    app.include_router(router)
    if static_dir:
        from fastapi.staticfiles import StaticFiles
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="frontend")
    return app
