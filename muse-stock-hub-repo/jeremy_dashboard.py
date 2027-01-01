"""
Jeremy Lefebvre (@HolySmokas) Style — Practical Investing & Position Sizing Dashboard
-------------------------------------------------------------------------------------
Disclaimer: Educational recreation of a practical stock-picking & risk management
framework. Not financial advice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf


@st.cache_data(ttl=900, show_spinner=False)
def load_jeremy_data(ticker: str) -> pd.DataFrame:
    df = yf.download(
        ticker.strip().upper(),
        period="2y",
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    out = df[cols].dropna(subset=["Close"]).copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert(None)
    out.index = idx
    return out[~out.index.duplicated(keep="last")].sort_index()


def _market_cycle(price: float, sma50: float, sma200: float, dd_52w: float, rsi14: float) -> tuple[str, str]:
    if dd_52w <= -30.0 or rsi14 < 33.0:
        return (
            "Panic / Fear Zone",
            "Crowd is panicked. Great time to build a starter position slowly in quality businesses.",
        )
    if price < sma200 and dd_52w <= -15.0:
        return (
            "Accumulation / Base Building",
            "Sentiment is washed out. Scale in carefully near support—no rushing all-in.",
        )
    if price > sma200 * 1.25 and rsi14 > 68.0:
        return (
            "Euphoria / Stretched",
            "Everyone loves it here. Protect gains and avoid chasing green candles.",
        )
    if price < sma50 and price >= sma200 * 0.95:
        return (
            "Distribution / Pullback",
            "Expect chop. Keep cash ready and let price prove support before adding.",
        )
    return (
        "Healthy Uptrend",
        "Trend is intact. Add on pullbacks toward support and respect position limits.",
    )


def render_jeremy_dashboard() -> None:
    st.title("Jeremy Lefebvre (@HolySmokas) — Practical Stock & Risk Dashboard")
    st.caption("Educational recreation focused on real money management, cycles, and position sizing. Not financial advice.")
    st.warning("Risk Rule Always On: Never put more than 25% of your total portfolio in a single stock.")

    active = str(st.session_state.get("active_ticker") or "NVDA").strip().upper() or "NVDA"
    if "jeremy_ticker_input" not in st.session_state:
        st.session_state["jeremy_ticker_input"] = active

    def _sync_jeremy() -> None:
        tk = str(st.session_state.get("jeremy_ticker_input", "NVDA")).strip().upper() or "NVDA"
        st.session_state["jeremy_ticker_input"] = tk
        st.session_state["active_ticker"] = tk
        st.session_state["portal_global_ticker"] = tk

    c1, c2 = st.columns([1.4, 1.0])
    with c1:
        ticker = (
            st.text_input("Ticker Symbol", key="jeremy_ticker_input", on_change=_sync_jeremy)
            .strip()
            .upper()
            or "NVDA"
        )
    with c2:
        portfolio_size = st.number_input(
            "Total Portfolio Size ($)",
            min_value=500.0,
            value=50000.0,
            step=1000.0,
            key="jeremy_port",
        )

    st.session_state["active_ticker"] = ticker

    df = load_jeremy_data(ticker)
    if df.empty or len(df) < 50:
        st.error(f"Could not load enough data for {ticker}.")
        return

    close = df["Close"].astype(float)
    price = float(close.iloc[-1])
    sma50 = float(close.rolling(50).mean().iloc[-1])
    sma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else sma50
    high_52w = float(df.tail(252)["High"].max())
    low_52w = float(df.tail(252)["Low"].min())
    dd_52w = ((price / high_52w) - 1.0) * 100.0

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    rs = gain / loss
    rsi14 = float((100.0 - (100.0 / (1.0 + rs))).iloc[-1]) if not np.isnan(rs.iloc[-1]) else 50.0

    cycle_label, cycle_note = _market_cycle(price, sma50, sma200, dd_52w, rsi14)

    support = round(min(sma200, float(df.tail(60)["Low"].min())), 2)
    resistance = round(max(float(df.tail(60)["High"].max()), sma50 * 1.04), 2)
    entry_low = round(max(support, price * 0.94), 2)
    entry_high = round(min(price * 1.01, max(entry_low + 0.01, sma50)), 2)
    stop_loss = round(support * 0.92, 2)
    tp1 = round(max(resistance, price * 1.20), 2)
    tp2 = round(max(high_52w, tp1 * 1.15), 2)

    max_alloc_25 = portfolio_size * 0.25
    starter_alloc_10 = portfolio_size * 0.10
    max_shares = int(max_alloc_25 // max(price, 0.01))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Current Price", f"${price:,.2f}", f"{dd_52w:+.1f}% vs 52W High")
    m2.metric("Trend (vs 200 SMA)", "Bullish" if price >= sma200 else "Below 200 SMA", f"200 SMA ${sma200:,.2f}")
    m3.metric("Market Cycle", cycle_label)
    m4.metric("Max 25% Allocation", f"${max_alloc_25:,.0f}", f"~{max_shares} shares")

    sub = df.tail(220)
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=sub.index,
            open=sub["Open"],
            high=sub["High"],
            low=sub["Low"],
            close=sub["Close"],
            name=ticker,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sub.index,
            y=close.rolling(50).mean().reindex(sub.index),
            name="50 SMA",
            line=dict(color="#f59e0b", width=1.6),
        )
    )
    if len(close) >= 200:
        fig.add_trace(
            go.Scatter(
                x=sub.index,
                y=close.rolling(200).mean().reindex(sub.index),
                name="200 SMA",
                line=dict(color="#38bdf8", width=2.0),
            )
        )
    fig.add_hline(y=support, line_dash="dash", line_color="#10b981", annotation_text=f"Support ${support:,.2f}")
    fig.add_hline(y=resistance, line_dash="dash", line_color="#ef4444", annotation_text=f"Resistance ${resistance:,.2f}")
    fig.update_layout(
        title=f"{ticker} — Trend, Support & Resistance",
        template="plotly_dark",
        height=460,
        xaxis_rangeslider_visible=False,
    )
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

    left, right = st.columns(2)
    with left:
        st.subheader("Market Cycle Context")
        st.write(f"**Phase:** {cycle_label}")
        st.write(cycle_note)
        st.write(f"- **RSI (14):** `{rsi14:.1f}` | **52W Range:** `${low_52w:,.2f}` – `${high_52w:,.2f}`")
        st.subheader("Position Sizing Calculator (25% Cap)")
        st.write(f"- **Starter Tranche (10%):** `${starter_alloc_10:,.0f}` ({int(starter_alloc_10 // max(price, 0.01))} shares)")
        st.write(f"- **Absolute Max Single-Name (25%):** `${max_alloc_25:,.0f}` ({max_shares} shares)")
    with right:
        st.subheader("Trade Plan & Scale-Out Levels")
        st.write(f"- **Ideal Entry Zone:** `${entry_low:,.2f}` – `${entry_high:,.2f}`")
        st.write(f"- **Stop Loss / Invalidation:** `${stop_loss:,.2f}`")
        st.write(f"- **Primary Exit / Scale-Out 1 (trim 25–33%):** `${tp1:,.2f}`")
        st.write(f"- **Take Profit 2 (trim another 25–33%):** `${tp2:,.2f}`")
        st.info(
            f"**How competent investors turn this into $$$:** Buy fear in tranches inside `${entry_low:,.2f}–${entry_high:,.2f}`, "
            f"cap exposure at **${max_alloc_25:,.0f} (25%)**, keep dry powder for red days, and let winners run while trimming into strength near `${tp1:,.2f}`."
        )


if __name__ == "__main__":
    st.set_page_config(page_title="Jeremy Lefebvre — Practical Stock Dashboard", page_icon="💰", layout="wide")
    render_jeremy_dashboard()
