"""
Danny Cheng (@dannycheng2022) Style — Multi-Year Cycle & Momentum Ribbon Dashboard
----------------------------------------------------------------------------------
Disclaimer: Educational recreation of a chart-focused, multi-year technical
framework. Not financial advice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf


@st.cache_data(ttl=900, show_spinner=False)
def load_danny_data(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker.strip().upper(), period="5y", interval="1wk", auto_adjust=True, progress=False, threads=False)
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


def render_danny_dashboard() -> None:
    st.title("Danny Cheng (@dannycheng2022) — Cycle, Momentum Bars & Ribbon")
    st.caption("Patient, multi-year (3–10 yr) cycle structure & early bottoming analysis. Not financial advice.")

    active = str(st.session_state.get("active_ticker") or "NVDA").strip().upper() or "NVDA"
    if "danny_ticker_input" not in st.session_state:
        st.session_state["danny_ticker_input"] = active

    def _sync_danny() -> None:
        tk = str(st.session_state.get("danny_ticker_input", "NVDA")).strip().upper() or "NVDA"
        st.session_state["danny_ticker_input"] = tk
        st.session_state["active_ticker"] = tk
        st.session_state["portal_global_ticker"] = tk

    ticker = st.text_input("Ticker Symbol (e.g., PLTR, NVDA, AMD)", key="danny_ticker_input", on_change=_sync_danny).strip().upper() or "NVDA"
    st.session_state["active_ticker"] = ticker

    df = load_danny_data(ticker)
    if df.empty or len(df) < 40:
        st.error(f"Insufficient weekly history for {ticker}.")
        return

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    vol = df["Volume"].fillna(0.0).astype(float)

    # Ribbon EMAs (8, 13, 21, 34, 55)
    ema8 = close.ewm(span=8, adjust=False).mean()
    ema13 = close.ewm(span=13, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema34 = close.ewm(span=34, adjust=False).mean()
    ema55 = close.ewm(span=55, adjust=False).mean()

    # Volatility Hole: weekly ATR / price < 25th percentile (compression before expansion)
    prev_c = close.shift(1).fillna(close)
    tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    natr = (tr.rolling(10).mean() / close) * 100.0
    vol_hole_mask = natr < float(natr.quantile(0.28))

    # Momentum Bar support & accumulation proxy (OBV-style flow)
    mom_spread = ((ema8 - ema34) / close) * 100.0
    signed_vol = np.where(close >= close.shift(1).fillna(close), vol, -vol)
    acc_line = pd.Series(signed_vol, index=df.index).rolling(13).sum()

    price = float(close.iloc[-1])
    mom_now = float(mom_spread.iloc[-1])
    ribbon_up = bool(ema8.iloc[-1] > ema21.iloc[-1] > ema55.iloc[-1])
    in_vol_hole = bool(vol_hole_mask.iloc[-1])

    if ribbon_up:
        phase = "Continuation / Ascending Ribbon"
        signal_str = "Strong"
    elif ema8.iloc[-1] > ema21.iloc[-1] and not ribbon_up:
        phase = "Mid-Term Reversal Attempt"
        signal_str = "Moderate-to-Strong"
    elif mom_now > float(mom_spread.iloc[-4]):
        phase = "Early Bottoming Signal"
        signal_str = "Emerging"
    else:
        phase = "Corrective / Descending Ribbon"
        signal_str = "Weak — Wait for Turn"

    mom_bar_support = round(float(df.tail(26)["Low"].quantile(0.25)), 2)
    must_clear = round(float(df.tail(26)["High"].max()), 2)
    accum_low = round(min(mom_bar_support, float(ema34.iloc[-1])), 2)
    accum_high = round(max(accum_low + 0.01, float(ema21.iloc[-1])), 2)
    invalidation = round(float(df.tail(52)["Low"].min()) * 0.96, 2)
    mid_target = round(must_clear * 1.25, 2)
    long_target = round(must_clear * 1.80, 2)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Spot", f"${price:,.2f}")
    k2.metric("Cycle Phase", phase.split("/")[0].strip())
    k3.metric("Bottoming Signal", signal_str)
    k4.metric("Volatility Hole", "ACTIVE" if in_vol_hole else "No")

    # 3-Panel Annotated Chart
    sub = df.tail(160)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.52, 0.24, 0.24], vertical_spacing=0.04)

    fig.add_trace(
        go.Candlestick(
            x=sub.index, open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"],
            name="Weekly", increasing_line_color="#10b981", decreasing_line_color="#ef4444",
        ),
        row=1, col=1,
    )
    # Highlight Volatility Holes on Price Panel
    vh_pts = sub[vol_hole_mask.reindex(sub.index).fillna(False)]
    if not vh_pts.empty:
        fig.add_trace(
            go.Scatter(
                x=vh_pts.index, y=vh_pts["Low"] * 0.97, mode="markers",
                marker=dict(color="#f59e0b", size=7, symbol="diamond"), name="Volatility Hole",
            ),
            row=1, col=1,
        )
    fig.add_hline(y=must_clear, line_dash="dash", line_color="#38bdf8", annotation_text=f"Must Clear (${must_clear:,.2f})", row=1, col=1)
    fig.add_hline(y=mom_bar_support, line_dash="dot", line_color="#10b981", annotation_text=f"Mom Bar Support (${mom_bar_support:,.2f})", row=1, col=1)

    # Panel 2: Momentum Ribbon
    for s_ema, lbl, col in [(ema8, "8 EMA", "#38bdf8"), (ema21, "21 EMA", "#a78bfa"), (ema34, "34 EMA", "#f59e0b"), (ema55, "55 EMA", "#ef4444")]:
        fig.add_trace(go.Scatter(x=sub.index, y=s_ema.reindex(sub.index), name=lbl, line=dict(color=col, width=1.4)), row=2, col=1)

    # Panel 3: Accumulation Strength
    acc_sub = acc_line.reindex(sub.index).fillna(0.0)
    fig.add_trace(
        go.Bar(x=sub.index, y=acc_sub, name="Accumulation Flow (13W)", marker_color=["#10b981" if v >= 0 else "#ef4444" for v in acc_sub]),
        row=3, col=1,
    )

    fig.update_layout(
        title=f"{ticker} — 3-Panel Cycle Chart (Momentum Bars, Volatility Holes, Ribbon & Accumulation)",
        template="plotly_dark", paper_bgcolor="#0b0f17", plot_bgcolor="#0b0f17",
        height=700, xaxis_rangeslider_visible=False,
    )
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

    c_l, c_r = st.columns(2)
    with c_l:
        st.subheader("Key Levels & Phase Assessment")
        st.write(f"- **Current Phase:** {phase}")
        st.write(f"- **Early Bottoming Signal Strength:** {signal_str}")
        st.write(f"- **Current Support (Momentum Bars):** `${mom_bar_support:,.2f}`")
        st.write(f"- **Key Level to Clear for Next Leg:** `${must_clear:,.2f}`")
    with c_r:
        st.subheader("Long-Term Cycle Execution Plan")
        st.write(f"- **Ideal Accumulation / Entry Zone:** `${accum_low:,.2f}` – `${accum_high:,.2f}`")
        st.write(f"- **Invalidation Level:** `${invalidation:,.2f}`")
        st.write(f"- **Mid-Term Target:** `${mid_target:,.2f}`")
        st.write(f"- **Longer-Term Cycle Target:** `${long_target:,.2f}`")


if __name__ == "__main__":
    st.set_page_config(page_title="Danny Cheng — Cycle & Ribbon", page_icon="🌀", layout="wide")
    render_danny_dashboard()
