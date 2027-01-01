import streamlit as st
from shared_dicarlo import render_dicarlo_panel

st.set_page_config(page_title="DiCarlo MTF Dashboard", page_icon="📐", layout="wide")
ticker = st.sidebar.text_input(
    "Ticker Symbol",
    value=st.session_state.get("active_ticker", "NVDA"),
).strip().upper() or "NVDA"
st.session_state["active_ticker"] = ticker
render_dicarlo_panel(ticker)
