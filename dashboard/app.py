"""
dashboard/app.py
────────────────
Streamlit Cloud entry point (free tier, no other host). `streamlit run` sees the
`app` below and serves, from one process:

  /              a Streamlit page (dashboard/page.py) that shows the web app full screen
  /trifusion/    the whole TriFusion app (src/api/main.py): the browser frontend plus the
                 live API, where Wav2Vec2 (voice), Whisper + RoBERTa (words) and the
                 LangGraph agent run on this server. The face model runs in the browser.

The models load in a background thread at start-up (downloaded once on a fresh host);
GET /trifusion/api/v1/health says "loading" until they are ready.
The old Streamlit dashboard is kept in dashboard/legacy_app.py and legacy_pages/.
"""
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TRIFUSION_OUTER_GZIP", "1")   # Streamlit compresses responses itself

from starlette.routing import Mount
from streamlit.starlette import App

from src.api.live_routes import reset_service, warm_models
from src.api.main import app as trifusion


def _groq_key_from_streamlit_secrets() -> None:
    """On Streamlit Cloud the key lives in the app's Secrets; the agent reads it from the environment."""
    if os.getenv("GROQ_API_KEY"):
        return
    try:
        import streamlit as st
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:          # no secrets configured: the agent uses its template replies
        return
    if isinstance(key, str) and key.strip():
        os.environ["GROQ_API_KEY"] = key.strip()


@asynccontextmanager
async def lifespan(_app):
    _groq_key_from_streamlit_secrets()
    warm_models()          # a mounted app's own lifespan does not run, so start the models here
    yield
    reset_service()


app = App("page.py", lifespan=lifespan, routes=[Mount("/trifusion", app=trifusion)])
