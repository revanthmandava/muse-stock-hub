import sys
from pathlib import Path
import streamlit as st

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from shared_tli import render_tli_dashboard

active = str(st.session_state.get("active_ticker") or "NVDA").strip().upper() or "NVDA"
if "tli_ticker_input" not in st.session_state:
    st.session_state["tli_ticker_input"] = active

def _on_tli_change() -> None:
    tk = str(st.session_state.get("tli_ticker_input", active)).strip().upper() or "NVDA"
    st.session_state["tli_ticker_input"] = tk
    st.session_state["active_ticker"] = tk
    st.session_state["portal_global_ticker"] = tk

ticker = st.text_input(
    "Ticker Symbol",
    key="tli_ticker_input",
    on_change=_on_tli_change,
).strip().upper() or active

st.session_state["active_ticker"] = ticker
allocation = st.sidebar.number_input("TLI Allocation ($)", min_value=500.0, value=10000.0, step=500.0, key="tli_alloc")
pieces = st.sidebar.slider("Scaling Tranches (Red Days)", min_value=2, max_value=10, value=5, key="tli_pieces")

render_tli_dashboard(ticker, allocation=allocation, pieces=pieces)
