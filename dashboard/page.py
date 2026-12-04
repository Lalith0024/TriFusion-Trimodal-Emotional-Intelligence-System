"""The Streamlit page: the TriFusion web app (served at ./trifusion/ by dashboard/app.py), full screen."""
import streamlit as st
import streamlit.components.v1 as components

APP_URL = "./trifusion/"

st.set_page_config(page_title="TriFusion", layout="wide", initial_sidebar_state="collapsed")
st.markdown(
    """<style>
    header, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {display: none !important;}
    .block-container {padding: 0 !important; max-width: 100% !important;}
    iframe {border: 0; display: block;}
    </style>""",
    unsafe_allow_html=True,
)
components.iframe(APP_URL, height=1400, scrolling=True)
st.caption(f"Trouble with the camera in this frame? [Open the app full screen]({APP_URL})")
