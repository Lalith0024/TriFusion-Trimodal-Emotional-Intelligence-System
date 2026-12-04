"""
src/api/main.py
───────────────
The one process that serves TriFusion.

  /              the browser app (frontend/). The webcam preview and the face
                 model run in the visitor's browser; no video reaches this server.
  /api/v1/...    live sessions (voice, words, fusion, agent) and the older
                 analysis routes.
  /health        liveness probe for Docker and the host.
  /docs          OpenAPI explorer.

Sessions and models live in process memory, so run it with ONE worker:

    uvicorn src.api.main:app --host 0.0.0.0 --port 7860
"""

import logging
import os
import stat
import sys
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")   # before any module reads os.getenv(); real env vars win

import anyio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.datastructures import Headers, MutableHeaders
from starlette.middleware.gzip import GZipMiddleware
from starlette.staticfiles import StaticFiles

from src.api.live_routes import reset_service, router as live_router, warm_models
from src.api.routes import router

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

FRONTEND_DIR = ROOT / "frontend"

# Same policy as the <meta> tag in frontend/index.html (tests/test_app_shell.py keeps the
# two in step). Sent as a header as well because a <meta> policy does not reach the face
# worker, and cannot say who may embed the page.
CSP = (
    "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; "
    "img-src 'self' data: blob:; media-src 'self' blob: mediastream:; "
    "connect-src 'self' blob: https://cdn.jsdelivr.net; worker-src 'self'; "
    "object-src 'none'; base-uri 'none'; form-action 'none'"
)
# Hugging Face shows a Space inside an iframe on huggingface.co; the Streamlit app embeds it too.
FRAME_ANCESTORS = " ".join(os.getenv(
    "FRAME_ANCESTORS", "'self' https://huggingface.co https://*.streamlit.app").split())
# Swagger UI is one generated page with an inline script and CDN assets; it shows no user content.
DOCS_CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "img-src 'self' data: https://fastapi.tiangolo.com; object-src 'none'; base-uri 'none'"
)
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(self), microphone=(self), geolocation=(), payment=(), usb=()",
    "Strict-Transport-Security": "max-age=31536000",   # browsers ignore it over plain http
}
# Already dense: gzip costs CPU on every request and saves under 15 % of these.
NO_GZIP = (".onnx", ".tflite", ".png")
# Mounted inside Streamlit (dashboard/app.py), whose own gzip middleware wraps every
# response: compressing here as well makes it fail, so this app leaves gzip to Streamlit.
OUTER_GZIP = os.getenv("TRIFUSION_OUTER_GZIP", "").strip().lower() in ("1", "true")


class SecurityHeaders:
    """Adds the security headers to every response, and "no-store" where nothing chose a cache rule."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"][len(scope.get("root_path", "")):] if scope["path"].startswith(scope.get("root_path", "")) else scope["path"]
        csp = DOCS_CSP if path == "/docs" else CSP   # also when mounted under a prefix (Streamlit)

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["Content-Security-Policy"] = f"{csp}; frame-ancestors {FRAME_ANCESTORS}"
                for name, value in SECURITY_HEADERS.items():
                    headers[name] = value
                headers.setdefault("Cache-Control", "no-store")
            await send(message)

        await self.app(scope, receive, send_with_headers)


class Compress:
    """Gzip on the fly, except for the dense binary assets."""

    def __init__(self, app):
        self.plain = app
        self.gzip = GZipMiddleware(app, minimum_size=1024, compresslevel=5)

    async def __call__(self, scope, receive, send):
        skip = scope["type"] == "http" and scope["path"].endswith(NO_GZIP)
        await (self.plain if skip else self.gzip)(scope, receive, send)


class Frontend(StaticFiles):
    """
    The browser app. Every file is revalidated (ETag → 304), so a deploy shows up at once.
    The two 14 MB wasm runtimes are sent from a ready-made `<file>.wasm.gz` when the build
    made one (see the Dockerfile): 4 MB on the wire and no compression work per visitor.
    The browser checks their SHA-256 either way (frontend/js/config.js).
    """

    async def get_response(self, path, scope):
        if (not OUTER_GZIP and path.endswith(".wasm") and scope["method"] in ("GET", "HEAD")
                and "gzip" in Headers(scope=scope).get("accept-encoding", "")):
            try:
                full_path, stat_result = await anyio.to_thread.run_sync(self.lookup_path, path + ".gz")
            except (OSError, ValueError):
                stat_result = None
            if stat_result is not None and stat.S_ISREG(stat_result.st_mode):
                response = self.file_response(full_path, stat_result, scope)
                response.headers["Content-Encoding"] = "gzip"
                response.headers["Vary"] = "Accept-Encoding"
                return response
        return await super().get_response(path, scope)

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def _warn_if_low_memory() -> None:
    """The models are never swapped for made-up results; a small host just gets told why they fail."""
    try:
        import psutil
    except ImportError:
        return
    free_gb = psutil.virtual_memory().available / 2 ** 30
    if free_gb < 2.0:
        logger.warning("Only %.1f GB of RAM is free; the voice and text models need about 2 GB.", free_gb)


@asynccontextmanager
async def lifespan(_: FastAPI):
    _warn_if_low_memory()
    warm_models()      # background thread; GET /api/v1/health says "loading" until they are ready
    yield
    reset_service()


app = FastAPI(
    title="TriFusion API",
    description="Trimodal emotion AI: face, voice and words fused live, with a LangGraph wellness agent.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url=None,
    lifespan=lifespan,
)

# The browser app is same-origin and needs no CORS; this list is for other local tools.
_DEFAULT_ORIGINS = "http://localhost:8501,http://127.0.0.1:8501,http://localhost:3000"
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("ALLOWED_ORIGINS", _DEFAULT_ORIGINS).split(",") if o.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
if not OUTER_GZIP:
    app.add_middleware(Compress)
app.add_middleware(SecurityHeaders)   # added last = outermost: also covers error responses

app.include_router(live_router)       # first: it owns GET /api/v1/health
app.include_router(router, prefix="/api/v1", tags=["TriFusion"])


@app.get("/health", tags=["System"])
def health_check():
    """Liveness only. Model readiness is GET /api/v1/health."""
    return {"status": "ok", "service": "trifusion", "version": app.version}


if FRONTEND_DIR.is_dir():   # last, so every route above wins over a file of the same name
    app.mount("/", Frontend(directory=FRONTEND_DIR, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "7860")))
