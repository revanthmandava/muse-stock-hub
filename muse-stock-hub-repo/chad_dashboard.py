"""
chad. (@chad_ventures) Style — Pure Multi-Timeframe Technical Analysis Dashboard
--------------------------------------------------------------------------------
Disclaimer: Educational recreation of a level-based technical analysis framework.
Not financial advice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf


@st.cache_data(ttl=900, show_spinner=False)
def load_chad_ohlcv(symbol: str, period: str, interval: str) -> pd.DataFrame:
    df = yf.download(symbol.strip().upper(), period=period, interval=interval, auto_adjust=True, progress=False, threads=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    out = df[[c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]].dropna(subset=["Close"]).copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert(None)
    out.index = idx
    return out[~out.index.duplicated(keep="last")].sort_index()


def _detect_candles(df: pd.DataFrame) -> list[str]:
    notes: list[str] = []
    if len(df) < 3:
        return notes
    last = df.iloc[-1]
    prev = df.iloc[-2]
    o, h, l, c = float(last["Open"]), float(last["High"]), float(last["Low"]), float(last["Close"])
    po, ph, pl, pc = float(prev["Open"]), float(prev["High"]), float(prev["Low"]), float(prev["Close"])
    body = abs(c - o)
    lower_wick = min(o, c) - l
    upper_wick = h - max(o, c)

    if body > 0 and lower_wick >= 2.0 * body and upper_wick <= 0.6 * body:
        notes.append("Hammer / Lower-Wick Rejection on latest bar")
    if c > o and pc < po and c >= po and o <= pc:
        notes.append("Bullish Engulfing candle")
    if c < o and pc > po and o >= pc and c <= po:
        notes.append("Bearish Engulfing candle")
    if abs(l - pl) / max(c, 1e-6) <= 0.004:
        notes.append("Tweezer Bottom candidate (equal lows)")
    if not notes:
        notes.append("No textbook reversal candle on latest bar — trade level structure")
    return notes


def _fib_chart(df: pd.DataFrame, title: str, fibs: dict[str, float]) -> go.Figure:
    sub = df.tail(130)
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=sub.index, open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"],
            name=title, increasing_line_color="#10b981", decreasing_line_color="#ef4444",
        )
    )
    for lbl, px in fibs.items():
        fig.add_hline(y=px, line_dash="dot", line_width=1.0, annotation_text=f"{lbl} (${px:,.2f})", annotation_position="right")
    fig.update_layout(
        title=title, template="plotly_dark", paper_bgcolor="#0b0f17", plot_bgcolor="#0b0f17",
        height=440, xaxis_rangeslider_visible=False,
    )
    return fig


def render_chad_dashboard() -> None:
    st.title("chad. (@chad_ventures) — Multi-Timeframe Fib & Price Action")
    st.caption("Calm, precise, level-based technical analysis. Educational only — not financial advice.")

    active = str(st.session_state.get("active_ticker") or "NVDA").strip().upper() or "NVDA"
    if "chad_ticker_input" not in st.session_state:
        st.session_state["chad_ticker_input"] = active

    def _sync_chad() -> None:
        tk = str(st.session_state.get("chad_ticker_input", "NVDA")).strip().upper() or "NVDA"
        st.session_state["chad_ticker_input"] = tk
        st.session_state["active_ticker"] = tk
        st.session_state["portal_global_ticker"] = tk

    c1, c2 = st.columns([1.4, 1.0])
    with c1:
        symbol = st.text_input("Ticker / Symbol", key="chad_ticker_input", on_change=_sync_chad).strip().upper() or "NVDA"
    with c2:
        asset_class = st.selectbox("Asset Class", ["Stock", "Crypto", "Index"], index=0, key="chad_asset")

    # Auto-append -USD / ^ hints if user selects Crypto/Index without suffix
    fetch_sym = symbol
    if asset_class == "Crypto" and "-" not in symbol:
        fetch_sym = f"{symbol}-USD"
    elif asset_class == "Index" and not symbol.startswith("^"):
        fetch_sym = f"^{symbol}"

    st.session_state["active_ticker"] = symbol

    df_d = load_chad_ohlcv(fetch_sym, "1y", "1d")
    df_w = load_chad_ohlcv(fetch_sym, "3y", "1wk")

    if df_d.empty or df_w.empty:
        st.error(f"Could not load Daily/Weekly data for {fetch_sym}.")
        return

    price = float(df_d["Close"].iloc[-1])
    swing_high = float(df_w.tail(52)["High"].max())
    swing_low = float(df_w.tail(52)["Low"].min())
    span = max(swing_high - swing_low, 1e-6)

    fibs = {
        "Fib 0.618": round(swing_high - 0.618 * span, 2),
        "Fib 0.786": round(swing_high - 0.786 * span, 2),
        "Fib 0.886": round(swing_high - 0.886 * span, 2),
        "Fib 1.000 (Low)": round(swing_low, 2),
        "Ext 1.272": round(swing_low + 1.272 * span, 2),
        "Ext 1.618": round(swing_low + 1.618 * span, 2),
    }

    candles = _detect_candles(df_d)
    d_trend_up = price >= float(df_d["Close"].rolling(50).mean().iloc[-1])
    w_trend_up = price >= float(df_w["Close"].rolling(20).mean().iloc[-1])
    score = 50 + (20 if d_trend_up else 0) + (20 if w_trend_up else 0) + (10 if any("Bullish" in x or "Hammer" in x or "Tweezer" in x for x in candles) else 0)

    entry_low = fibs["Fib 0.886"]
    entry_high = fibs["Fib 0.786"]
    stop_loss = round(swing_low * 0.96, 2)
    t1 = fibs["Ext 1.272"]
    t2 = fibs["Ext 1.618"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Spot", f"${price:,.2f}")
    k2.metric("Daily / Weekly Bias", f"{'Up' if d_trend_up else 'Down'} / {'Up' if w_trend_up else 'Down'}")
    k3.metric("Setup Quality", f"{score}/100")
    k4.metric("Deep Fib Pocket", f"${entry_low:,.2f}–${entry_high:,.2f}")

    # Side-by-side Daily + Weekly
    col_d, col_w = st.columns(2)
    with col_d:
        st.plotly_chart(_fib_chart(df_d, f"{fetch_sym} — Daily", fibs), width="stretch", config={"displaylogo": False})
    with col_w:
        st.plotly_chart(_fib_chart(df_w, f"{fetch_sym} — Weekly", fibs), width="stretch", config={"displaylogo": False})

    l_col, r_col = st.columns([1.1, 1.0])
    with l_col:
        st.subheader("Key Support & Resistance Table")
        rows = [{"Level": k, "Price": f"${v:,.2f}", "vs Spot": f"{(price / v - 1) * 100:+.1f}%"} for k, v in fibs.items()]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    with r_col:
        st.subheader("Execution Levels & Pattern Notes")
        st.write(f"- **High-Probability Entry Zone:** `${entry_low:,.2f}` – `${entry_high:,.2f}` (0.786–0.886 Fib pocket)")
        st.write(f"- **Stop Loss:** `${stop_loss:,.2f}`")
        st.write(f"- **Target 1 (1.272 Ext):** `${t1:,.2f}`")
        st.write(f"- **Target 2 (1.618 Ext):** `${t2:,.2f}`")
        st.markdown("**Candlestick Pattern Notes**")
        for n in candles:
            st.write(f"- {n}")
        st.caption("Custom Indicator Slot: Meridian-style regime/confluence overlay can be plugged into the Weekly panel.")


if __name__ == "__main__":
    st.set_page_config(page_title="chad. — Pure TA & Fibs", page_icon="📐", layout="wide")
    render_chad_dashboard()
