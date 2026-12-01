"""Multiple Disease Prediction System - Streamlit entry point.

Run with:  streamlit run multiplediseaseprediction.py
"""

import streamlit as st

from mdps.pages import DISCLAIMER, build_navigation

st.set_page_config(
    page_title="Multiple Disease Prediction System",
    page_icon=":material/stethoscope:",
    layout="wide",
)

# Streamlit forgets widget values when you leave a page; re-saving them keeps
# each form filled in while you switch between pages.
for _k in [k for k in st.session_state if str(k).startswith("in:")]:
    st.session_state[_k] = st.session_state[_k]

nav = build_navigation()
with st.sidebar:
    st.caption(DISCLAIMER)
nav.run()
