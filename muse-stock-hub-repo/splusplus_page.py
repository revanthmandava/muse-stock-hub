import streamlit as st
from shared_splusplus import render_splus_panel

st.set_page_config(page_title="S++ Swing Scanner", page_icon="⚡", layout="wide")
ticker = st.sidebar.text_input(
    "Ticker Symbol",
    value=st.session_state.get("active_ticker", "NVDA"),
).strip().upper() or "NVDA"
benchmark = st.sidebar.selectbox("RS Benchmark", ["QQQ", "SPY"], index=0)
st.session_state["active_ticker"] = ticker
render_splus_panel(ticker, benchmark=benchmark)
