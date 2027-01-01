"""
The Long Investor (@TheLongInvest) framework module for lti-stock-dashboard.
Educational recreation of a long-term value + technical framework. Not financial advice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf

FIB_LEVELS = (0.382, 0.5, 0.618, 0.786, 0.886)


@dataclass
class TLIReport:
    ticker: str
    last_close: float
    wma_200: Optional[float]
    swing_low: float
    swing_high: float
    fibs: Dict[float, float]
    buy_zone_low: float
    buy_zone_high: float
    status_200wma: str
    wave_label: str
    wave2_candidate: bool
    bias: str
    invalidation: float
    target_wave3: float
    target_wave5: float
    fcf_text: str
    rev_growth_text: str
    margins_text: str
    rules: Dict[str, bool]


@st.cache_data(ttl=900, show_spinner=False)
def fetch_ohlcv(ticker: str, period: str, interval: str) -> pd.DataFrame:
    df = yf.download(
        tickers=ticker.strip().upper(),
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    out = df[cols].dropna(how="all").copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert(None)
    out.index = idx
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out.dropna(subset=["Close"])


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_fundamentals(ticker: str) -> Tuple[str, str, str]:
    fcf_txt = "Verify in 10-K / FCF statement"
    rev_txt = "Verify YoY revenue growth"
    margin_txt = "Verify operating & FCF margins"
    try:
        info = yf.Ticker(ticker.strip().upper()).info or {}
        fcf = info.get("freeCashflow")
        if isinstance(fcf, (int, float)) and not np.isnan(fcf):
            fcf_txt = f"${fcf / 1e9:,.2f}B (yfinance)"
        rev_g = info.get("revenueGrowth")
        if isinstance(rev_g, (int, float)) and not np.isnan(rev_g):
            rev_txt = f"{rev_g * 100:+.1f}% YoY (yfinance)"
        parts = []
        op_m = info.get("operatingMargins")
        pm = info.get("profitMargins")
        if isinstance(op_m, (int, float)) and not np.isnan(op_m):
            parts.append(f"Op {op_m * 100:.1f}%")
        if isinstance(pm, (int, float)) and not np.isnan(pm):
            parts.append(f"Net {pm * 100:.1f}%")
        if parts:
            margin_txt = " / ".join(parts) + " (yfinance)"
    except Exception:
        pass
    return fcf_txt, rev_txt, margin_txt


def fib_retracements(swing_low: float, swing_high: float) -> Dict[float, float]:
    span = max(swing_high - swing_low, 1e-6)
    return {lvl: round(swing_high - span * lvl, 2) for lvl in FIB_LEVELS}


def wave_helper(df_w: pd.DataFrame) -> Tuple[str, bool, float, float]:
    close = df_w["Close"].astype(float).tail(min(156, len(df_w)))
    last = float(close.iloc[-1])
    if len(close) < 25:
        return "Early / limited weekly swings (Wave 1-2 check)", False, round(last * 1.25, 2), round(last * 1.6, 2)
    chunks = np.array_split(close.to_numpy(), 5)
    p0, p1, p2, p3, p4 = [float(c[-1]) for c in chunks]
    wave2_cand = bool((p1 > p0) and (p4 <= p1 * 1.05) and (p4 >= p0 * 0.85))
    if wave2_cand:
        label = "Possible Wave 2 Pullback (watch 0.618–0.786 Fib & 200 WMA)"
    elif p3 > p1 > p0 and p4 < p3:
        label = "Possible Wave 4 / Corrective Consolidation"
    elif p4 < p2 < p0:
        label = "Possible A-B-C Correction (avoid catching falling knife)"
    else:
        label = "Possible Wave 1–3 Markup Structure"
    wave1_span = max(p1 - p0, last * 0.15)
    t3 = round(max(p3, last + wave1_span * 1.25), 2)
    t5 = round(max(t3 * 1.2, last + wave1_span * 2.1), 2)
    return label, wave2_cand, t3, t5


def build_tli_report(ticker: str, lookback_wks: int = 156) -> Optional[TLIReport]:
    df_w = fetch_ohlcv(ticker, "max", "1wk")
    if df_w.empty or len(df_w) < 20:
        return None
    close_w = df_w["Close"].astype(float)
    last_close = float(close_w.iloc[-1])

    wma200_s = close_w.rolling(200).mean()
    wma_200 = float(wma200_s.iloc[-1]) if (len(close_w) >= 200 and not np.isnan(wma200_s.iloc[-1])) else None

    win = df_w.tail(min(lookback_wks, len(df_w)))
    swing_low = float(win["Low"].min())
    swing_high = float(win["High"].max())
    fibs = fib_retracements(swing_low, swing_high)

    zone_anchors = [fibs[0.618], fibs[0.786]]
    if wma_200 is not None:
        zone_anchors.append(wma_200)
    buy_zone_high = round(max(zone_anchors), 2)
    buy_zone_low = round(min(fibs[0.886], min(zone_anchors) * 0.96), 2)
    if buy_zone_low > buy_zone_high:
        buy_zone_low, buy_zone_high = buy_zone_high, buy_zone_low

    if wma_200 is None:
        status_200 = "Under 200 weeks of history"
    elif last_close < wma_200 * 0.97:
        status_200 = f"Below 200 WMA ({((last_close / wma_200) - 1) * 100:+.1f}%)"
    elif last_close <= wma_200 * 1.05:
        status_200 = f"Testing / Reclaiming 200 WMA ({((last_close / wma_200) - 1) * 100:+.1f}%)"
    else:
        status_200 = f"Above 200 WMA ({((last_close / wma_200) - 1) * 100:+.1f}%)"

    wave_label, wave2_cand, t3, t5 = wave_helper(df_w)
    fcf_txt, rev_txt, margin_txt = fetch_fundamentals(ticker)
    invalidation = round(min(fibs[0.886] * 0.94, swing_low * 0.95), 2)

    in_zone = buy_zone_low * 0.95 <= last_close <= buy_zone_high * 1.06
    if (in_zone or (wma_200 is not None and last_close <= wma_200 * 1.05)) and last_close > invalidation:
        bias = "Strong Accumulation"
    elif last_close <= buy_zone_high * 1.25:
        bias = "Watch"
    else:
        bias = "Avoid"

    rules = {
        "In or near Buy Zone (200 WMA / 0.618–0.786 Fib)": in_zone,
        "Potential Wave 2 / Pullback Structure": wave2_cand or "Pullback" in wave_label,
        "Above Weekly Invalidation Floor": last_close > invalidation,
        "FCF Data Present (Confirm Durability)": "Verify" not in fcf_txt,
        "All-Cash / No Leverage / No Options Discipline": True,
    }

    return TLIReport(
        ticker=ticker.upper(),
        last_close=last_close,
        wma_200=wma_200,
        swing_low=swing_low,
        swing_high=swing_high,
        fibs=fibs,
        buy_zone_low=buy_zone_low,
        buy_zone_high=buy_zone_high,
        status_200wma=status_200,
        wave_label=wave_label,
        wave2_candidate=wave2_cand,
        bias=bias,
        invalidation=invalidation,
        target_wave3=t3,
        target_wave5=t5,
        fcf_text=fcf_txt,
        rev_growth_text=rev_txt,
        margins_text=margin_txt,
        rules=rules,
    )


def weekly_chart(df_w: pd.DataFrame, r: TLIReport) -> go.Figure:
    sub = df_w.tail(260).copy()
    wma200 = df_w["Close"].rolling(200).mean().reindex(sub.index)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.05)
    fig.add_trace(
        go.Candlestick(
            x=sub.index, open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"],
            name="Weekly", increasing_line_color="#10b981", decreasing_line_color="#ef4444",
        ),
        row=1, col=1,
    )
    if wma200.notna().any():
        fig.add_trace(go.Scatter(x=sub.index, y=wma200, name="200 WMA", line=dict(color="#f59e0b", width=2.4)), row=1, col=1)
    fig.add_hrect(y0=r.buy_zone_low, y1=r.buy_zone_high, fillcolor="rgba(16,185,129,0.16)", line_width=0, row=1, col=1)
    for lvl, px in r.fibs.items():
        fig.add_hline(y=px, line_dash="dash", line_width=1.0, annotation_text=f"Fib {lvl:.3f}", row=1, col=1)
    fig.add_trace(go.Bar(x=sub.index, y=sub["Volume"].fillna(0.0), name="Volume", marker_color="#475569"), row=2, col=1)
    fig.update_layout(
        title=f"{r.ticker} — Weekly Primary (200 WMA, Fibs & Buy Zone)",
        template="plotly_dark", height=540, xaxis_rangeslider_visible=False,
    )
    return fig


def timeframe_chart(df: pd.DataFrame, title: str, bars: int, ma_len: Optional[int] = None) -> go.Figure:
    sub = df.tail(bars).copy()
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=sub.index, open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"],
            name=title, increasing_line_color="#10b981", decreasing_line_color="#ef4444",
        )
    )
    if ma_len and len(df) >= ma_len:
        ma = df["Close"].rolling(ma_len).mean().reindex(sub.index)
        fig.add_trace(go.Scatter(x=sub.index, y=ma, name=f"{ma_len} MA", line=dict(color="#38bdf8", width=1.6)))
    fig.update_layout(title=title, template="plotly_dark", height=380, xaxis_rangeslider_visible=False)
    return fig


def render_tli_dashboard(ticker: str, allocation: float = 10000.0, pieces: int = 5) -> None:
    st.title(f"The Long Investor Framework — {ticker.upper()}")
    st.caption("Educational recreation of a long-term value + technical framework. Not financial advice.")

    r = build_tli_report(ticker)
    df_w = fetch_ohlcv(ticker, "max", "1wk")
    df_m = fetch_ohlcv(ticker, "max", "1mo")
    df_d = fetch_ohlcv(ticker, "2y", "1d")

    if r is None or df_w.empty:
        st.error(f"Could not load weekly data for {ticker.upper()}.")
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Last Close", f"${r.last_close:,.2f}")
    c2.metric("200 WMA", f"${r.wma_200:,.2f}" if r.wma_200 else "N/A")
    c3.metric("Buy Zone", f"${r.buy_zone_low:,.0f}–${r.buy_zone_high:,.0f}")
    c4.metric("Overall Bias", r.bias)
    c5.metric("Wave 3 Target", f"${r.target_wave3:,.2f}")

    left, right = st.columns([1.25, 1.0])
    with left:
        st.subheader("Analysis & Scaling Guidance")
        st.write(f"- **200 WMA Status:** {r.status_200wma}")
        st.write(f"- **Elliott Wave Helper:** {r.wave_label}")
        st.write(f"- **Scaling Plan:** {pieces} equal pieces (~${allocation / max(pieces, 1):,.0f} each) on red days; build average cost around the 200 WMA.")
        st.write(f"- **Invalidation:** Weekly close below `${r.invalidation:,.2f}`")
        st.write(f"- **Long-Term Targets:** Wave 3 `${r.target_wave3:,.2f}` | Wave 5 `${r.target_wave5:,.2f}`")
    with right:
        st.subheader("Fundamental Quick Check & Rules")
        st.write(f"- **FCF:** {r.fcf_text}")
        st.write(f"- **Revenue Growth:** {r.rev_growth_text}")
        st.write(f"- **Margins:** {r.margins_text}")
        for label, passed in r.rules.items():
            st.checkbox(label, value=passed, disabled=True, key=f"tli_rule_{r.ticker}_{label}")

    st.plotly_chart(weekly_chart(df_w, r), width="stretch", config={"displaylogo": False})

    m_col, d_col = st.columns(2)
    with m_col:
        if not df_m.empty:
            st.plotly_chart(timeframe_chart(df_m, f"{r.ticker} — Monthly", 120), width="stretch", config={"displaylogo": False})
    with d_col:
        if not df_d.empty:
            st.plotly_chart(timeframe_chart(df_d, f"{r.ticker} — Daily (200 DMA)", 180, 200), width="stretch", config={"displaylogo": False})

    rows = [
        {"Level": "200 WMA", "Price": f"${r.wma_200:,.2f}" if r.wma_200 else "N/A"},
        {"Level": "Buy Zone Low", "Price": f"${r.buy_zone_low:,.2f}"},
        {"Level": "Buy Zone High", "Price": f"${r.buy_zone_high:,.2f}"},
        {"Level": "Swing Low", "Price": f"${r.swing_low:,.2f}"},
        {"Level": "Swing High", "Price": f"${r.swing_high:,.2f}"},
        {"Level": "Invalidation", "Price": f"${r.invalidation:,.2f}"},
    ] + [{"Level": f"Fib {k:.3f}", "Price": f"${v:,.2f}"} for k, v in r.fibs.items()]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
