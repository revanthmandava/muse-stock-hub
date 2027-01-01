import sys
from pathlib import Path
import streamlit as st

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from shared_venu import render_venu_dashboard

active = str(st.session_state.get("active_ticker") or "NVDA").strip().upper() or "NVDA"
if "venu_ticker_input" not in st.session_state:
    st.session_state["venu_ticker_input"] = active

def _sync_venu_ticker() -> None:
    tk = str(st.session_state.get("venu_ticker_input", active)).strip().upper() or "NVDA"
    st.session_state["venu_ticker_input"] = tk
    st.session_state["active_ticker"] = tk
    st.session_state["portal_global_ticker"] = tk

ticker = st.text_input("Ticker Symbol", key="venu_ticker_input", on_change=_sync_venu_ticker).strip().upper() or active
st.session_state["active_ticker"] = ticker

benchmark = st.sidebar.selectbox("Venu RS Benchmark", ["QQQ", "SPY"], index=0, key="venu_bm")
show_rs = st.sidebar.checkbox("Show RS Sub-Panel", value=True, key="venu_show_rs")
thesis_note = st.sidebar.text_input("Theme / Leadership Note", value="", placeholder="e.g., AI networking leader", key="venu_note")

render_venu_dashboard(ticker, benchmark=benchmark, show_rs=show_rs, thesis_note=thesis_note)
