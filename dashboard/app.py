"""
dashboard/app.py
────────────────
Streamlit Cloud entry point. It shows the TriFusion web app (frontend/, published
to GitHub Pages) full screen. The face model runs in the visitor's browser, so this
needs no ML packages here (see dashboard/requirements.txt).

The full app (face + voice + words + agent) is `uvicorn src.api.main:app`; see README.
The old Streamlit dashboard is kept in dashboard/legacy_app.py and legacy_pages/.
"""
import os

import streamlit as st
import streamlit.components.v1 as components

APP_URL = os.environ.get(
    "TRIFUSION_APP_URL",
    "https://lalith0024.github.io/TriFusion-Trimodal-Emotional-Intelligence-System/",
)

st.set_page_config(page_title="TriFusion", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown(
    """<style>
    header, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {display: none !important;}
    .block-container {padding: 0 !important; max-width: 100% !important;}
    iframe {border: 0; display: block;}
    </style>""",
    unsafe_allow_html=True,
)
components.iframe(APP_URL, height=1400, scrolling=True)
st.caption(f"Trouble with the camera here? Open the app directly: {APP_URL}")
