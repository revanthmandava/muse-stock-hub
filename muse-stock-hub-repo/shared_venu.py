"""
Venu (@Venu_7_) Research-Driven Investor & Position Trading Framework
---------------------------------------------------------------------
Educational recreation of a research-driven position trading framework.
Not financial advice.

Mapped concepts:
  - Blend: Technical (~50%) + Fundamental (~30%) + Leadership/Theme + Common Sense.
  - Trend & Structure: 9 EMA, 21 EMA, 50 SMA, 200 SMA, higher highs/higher lows, Stage 1->2.
  - Volume Behavior: Up/down volume accumulation vs distribution + RVol.
  - Relative Strength: Leader check vs QQQ or SPY (including weak-market resilience).
  - Position Sizing & Risk: 3-8% starter guidance scaled by market regime, EMA/HL stops.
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


@dataclass
class VenuAnalysis:
    ticker: str
    benchmark: str
    last_close: float
    chg_pct: float
    ema9: float
    ema21: float
    sma50: float
    sma200: float
    sma50_rising: bool
    higher_lows: bool
    base_constructive: bool
    acc_ratio: float
    rvol: float
    rs_3m_pct: float
    rs_6m_pct: float
    bm_trend_ok: bool
    stage_label: str
    grade: str
    score: int
    max_score: int
    checks: Dict[str, bool]
    entry_low: float
    entry_high: float
    entry_mode: str
    stop_loss: float
    target_1: float
    target_2: float
    rr_t1: float
    pos_size_note: str
    horizon_note: str
    market_note: str
    fund_summary: Dict[str, str]
    levels: List[Dict[str, str]]


@st.cache_data(ttl=900, show_spinner=False)
def load_venu_ohlcv(symbol: str, period: str, interval: str) -> pd.DataFrame:
    df = yf.download(
        tickers=symbol.strip().upper(),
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
def load_venu_fundamentals(ticker: str) -> Dict[str, str]:
    out = {
        "Sector / Theme": "Verify theme durability",
        "Revenue Growth": "Verify YoY growth",
        "Margins": "Verify gross / op margins",
        "FCF": "Verify FCF conversion",
    }
    try:
        info = yf.Ticker(ticker.strip().upper()).info or {}
        sector = info.get("sector")
        industry = info.get("industry")
        if sector or industry:
            out["Sector / Theme"] = f"{sector or 'N/A'} — {industry or 'N/A'}"
        rev_g = info.get("revenueGrowth")
        if isinstance(rev_g, (int, float)) and not np.isnan(rev_g):
            out["Revenue Growth"] = f"{rev_g * 100:+.1f}% YoY"
        op_m = info.get("operatingMargins")
        gm = info.get("grossMargins")
        parts = []
        if isinstance(gm, (int, float)) and not np.isnan(gm):
            parts.append(f"Gross {gm * 100:.1f}%")
        if isinstance(op_m, (int, float)) and not np.isnan(op_m):
            parts.append(f"Op {op_m * 100:.1f}%")
        if parts:
            out["Margins"] = " | ".join(parts)
        fcf = info.get("freeCashflow")
        if isinstance(fcf, (int, float)) and not np.isnan(fcf):
            out["FCF"] = f"${fcf / 1e9:,.2f}B"
    except Exception:
        pass
    return out


def _stage_helper(close: pd.Series, sma50: pd.Series, sma200: pd.Series) -> str:
    c = float(close.iloc[-1])
    s50 = float(sma50.iloc[-1]) if not np.isnan(sma50.iloc[-1]) else c
    s200 = float(sma200.iloc[-1]) if not np.isnan(sma200.iloc[-1]) else s50
    slope50 = float(sma50.iloc[-1] - sma50.iloc[-10]) if len(sma50) >= 10 else 0.0
    slope200 = float(sma200.iloc[-1] - sma200.iloc[-20]) if len(sma200) >= 20 else 0.0

    if c > s50 and s50 >= s200 and slope50 > 0 and slope200 >= 0:
        return "Stage 2 (Uptrend)"
    if abs(c - s200) / max(s200, 1e-6) < 0.08 and abs(slope200) < s200 * 0.02:
        return "Stage 1 (Base)"
    if c < s200 and slope200 < 0:
        return "Stage 4 (Decline)"
    return "Stage 3 (Transition)"


def analyze_venu(ticker: str, df_d: pd.DataFrame, df_bm: pd.DataFrame, benchmark: str) -> VenuAnalysis:
    close = df_d["Close"].astype(float)
    vol = df_d["Volume"].fillna(0.0).astype(float) if "Volume" in df_d else pd.Series(0.0, index=df_d.index)

    ema9_s = close.ewm(span=9, adjust=False).mean()
    ema21_s = close.ewm(span=21, adjust=False).mean()
    sma50_s = close.rolling(50).mean()
    sma200_s = close.rolling(200).mean()

    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) > 1 else last_close
    chg_pct = ((last_close / prev_close) - 1.0) * 100.0 if prev_close else 0.0

    ema9 = float(ema9_s.iloc[-1])
    ema21 = float(ema21_s.iloc[-1])
    sma50 = float(sma50_s.iloc[-1]) if not np.isnan(sma50_s.iloc[-1]) else last_close
    sma200 = float(sma200_s.iloc[-1]) if not np.isnan(sma200_s.iloc[-1]) else sma50
    sma50_rising = bool(len(sma50_s) >= 11 and sma50_s.iloc[-1] > sma50_s.iloc[-10])

    # Higher lows across three 20-day windows
    lows = df_d["Low"].astype(float).tail(60)
    if len(lows) >= 60:
        l1, l2, l3 = float(lows.iloc[:20].min()), float(lows.iloc[20:40].min()), float(lows.iloc[40:].min())
        higher_lows = bool(l2 >= l1 * 0.98 and l3 >= l2 * 0.98)
    else:
        higher_lows = bool(last_close >= float(df_d["Low"].min()))

    # Base constructiveness (tightness over last 30 days)
    win30 = df_d.tail(min(30, len(df_d)))
    rng30_pct = ((float(win30["High"].max()) - float(win30["Low"].min())) / max(last_close, 1e-6)) * 100.0
    base_constructive = bool(rng30_pct <= 24.0 and last_close >= sma50 * 0.97)

    # Volume accumulation vs distribution (20d)
    win20 = df_d.tail(min(20, len(df_d)))
    rets = win20["Close"].pct_change().fillna(0.0)
    up_vol = float(win20.loc[rets > 0, "Volume"].sum()) if "Volume" in win20 else 0.0
    dn_vol = float(win20.loc[rets < 0, "Volume"].sum()) if "Volume" in win20 else 0.0
    acc_ratio = (up_vol / dn_vol) if dn_vol > 0 else (2.0 if up_vol > 0 else 1.0)
    avg_vol20 = float(vol.tail(21).iloc[:-1].mean()) if len(vol) > 1 else float(vol.mean())
    rvol = float(vol.iloc[-1] / avg_vol20) if avg_vol20 > 0 else 1.0

    # Relative Strength vs benchmark
    rs_3m_pct, rs_6m_pct, bm_trend_ok = 0.0, 0.0, True
    if not df_bm.empty:
        bm = df_bm["Close"].astype(float).reindex(close.index).ffill()
        bm_50 = bm.rolling(50).mean()
        bm_trend_ok = bool(len(bm_50) >= 1 and bm.iloc[-1] >= bm_50.iloc[-1])
        if len(close) > 63 and bm.iloc[-63] > 0 and close.iloc[-63] > 0:
            rs_3m_pct = ((last_close / close.iloc[-63]) - (float(bm.iloc[-1]) / float(bm.iloc[-63]))) * 100.0
        if len(close) > 126 and bm.iloc[-126] > 0 and close.iloc[-126] > 0:
            rs_6m_pct = ((last_close / close.iloc[-126]) - (float(bm.iloc[-1]) / float(bm.iloc[-126]))) * 100.0

    stage_label = _stage_helper(close, sma50_s, sma200_s)
    rs_ok = bool(rs_3m_pct > 0.0)

    checks = {
        "Price above 21 EMA & 50 SMA": (last_close > ema21) and (last_close > sma50),
        "EMA Stack / Rising 50 SMA": (ema9 >= ema21 * 0.99) and sma50_rising,
        "Higher Lows Structure": higher_lows,
        "Constructive Base / Range": base_constructive,
        "Volume Accumulation (>=1.1x)": acc_ratio >= 1.1,
        f"Relative Strength vs {benchmark}": rs_ok,
    }
    score = sum(int(v) for v in checks.values())
    max_score = len(checks)

    if score >= 5 and stage_label.startswith("Stage 2"):
        grade = "Strong Leader"
    elif score >= 4:
        grade = "Constructive"
    elif score >= 2:
        grade = "Watch"
    else:
        grade = "Weak"

    swing_low_20 = float(df_d.tail(min(20, len(df_d)))["Low"].min())
    swing_high_20 = float(df_d.tail(min(20, len(df_d)))["High"].max())
    high_52w = float(df_d.tail(min(252, len(df_d)))["High"].max())

    if last_close >= swing_high_20 * 0.995 and rvol >= 1.25:
        entry_mode = "Base breakout / retest"
        entry_low = round(swing_high_20 * 0.99, 2)
        entry_high = round(swing_high_20 * 1.02, 2)
    else:
        entry_mode = "Pullback to 9/21 EMA zone"
        entry_low = round(min(ema21, ema9) * 0.99, 2)
        entry_high = round(max(ema9, ema21 * 1.01), 2)
    if entry_low > entry_high:
        entry_low, entry_high = entry_high, entry_low

    stop_loss = round(min(ema21 * 0.96, swing_low_20 * 0.99), 2)
    mid_entry = max(0.5 * (entry_low + entry_high), stop_loss + 0.01)
    risk = max(mid_entry - stop_loss, last_close * 0.015)
    target_1 = round(max(swing_high_20 * 1.05, mid_entry + 2.0 * risk), 2)
    target_2 = round(max(high_52w * 1.05, target_1 + 1.5 * risk), 2)
    rr_t1 = round((target_1 - mid_entry) / risk, 2)

    if not bm_trend_ok:
        market_note = f"{benchmark} is below its 50 SMA — reduce exposure; only hold/size leaders with clear RS."
        pos_size_note = "Starter only (2–4% position cap) until benchmark reclaims 50 SMA."
    elif grade == "Strong Leader":
        market_note = f"{benchmark} constructive — lean into leaders, add on EMA pullbacks."
        pos_size_note = "Core position trade (5–8% depending on volatility & stop distance)."
    else:
        market_note = "Mixed tape — keep cash buffer and wait for cleaner base/EMA alignment."
        pos_size_note = "Small probe (3–5%) or alert only."

    horizon_note = (
        "Position trade (weeks–months) while holding 21 EMA / 50 SMA; trim/trail on exhaustion."
        if stage_label.startswith("Stage 2")
        else "Long-term watchlist / research; avoid heavy sizing until Stage 2 confirms."
    )

    fund_summary = load_venu_fundamentals(ticker)
    px = last_close
    levels = [
        {"Level": "9 EMA", "Price": f"${ema9:,.2f}", "vs Close": f"{(px/ema9-1)*100:+.1f}%"},
        {"Level": "21 EMA", "Price": f"${ema21:,.2f}", "vs Close": f"{(px/ema21-1)*100:+.1f}%"},
        {"Level": "50 SMA", "Price": f"${sma50:,.2f}", "vs Close": f"{(px/sma50-1)*100:+.1f}%"},
        {"Level": "200 SMA", "Price": f"${sma200:,.2f}", "vs Close": f"{(px/sma200-1)*100:+.1f}%"},
        {"Level": "20D High", "Price": f"${swing_high_20:,.2f}", "vs Close": f"{(px/swing_high_20-1)*100:+.1f}%"},
        {"Level": "20D Low", "Price": f"${swing_low_20:,.2f}", "vs Close": f"{(px/swing_low_20-1)*100:+.1f}%"},
        {"Level": "52W High", "Price": f"${high_52w:,.2f}", "vs Close": f"{(px/high_52w-1)*100:+.1f}%"},
    ]

    return VenuAnalysis(
        ticker=ticker.upper(),
        benchmark=benchmark,
        last_close=last_close,
        chg_pct=chg_pct,
        ema9=ema9,
        ema21=ema21,
        sma50=sma50,
        sma200=sma200,
        sma50_rising=sma50_rising,
        higher_lows=higher_lows,
        base_constructive=base_constructive,
        acc_ratio=acc_ratio,
        rvol=rvol,
        rs_3m_pct=rs_3m_pct,
        rs_6m_pct=rs_6m_pct,
        bm_trend_ok=bm_trend_ok,
        stage_label=stage_label,
        grade=grade,
        score=score,
        max_score=max_score,
        checks=checks,
        entry_low=entry_low,
        entry_high=entry_high,
        entry_mode=entry_mode,
        stop_loss=stop_loss,
        target_1=target_1,
        target_2=target_2,
        rr_t1=rr_t1,
        pos_size_note=pos_size_note,
        horizon_note=horizon_note,
        market_note=market_note,
        fund_summary=fund_summary,
        levels=levels,
    )


def build_venu_daily_chart(df_d: pd.DataFrame, df_bm: pd.DataFrame, a: VenuAnalysis, show_rs: bool) -> go.Figure:
    sub = df_d.tail(180).copy()
    close = sub["Close"]
    rows = 3 if show_rs else 2
    heights = [0.62, 0.20, 0.18] if show_rs else [0.74, 0.26]

    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, row_heights=heights, vertical_spacing=0.04)
    fig.add_trace(
        go.Candlestick(
            x=sub.index, open=sub["Open"], high=sub["High"], low=sub["Low"], close=close,
            name="Daily", increasing_line_color="#10b981", decreasing_line_color="#ef4444",
        ),
        row=1, col=1,
    )
    for span, name, col, width in [
        (9, "9 EMA", "#38bdf8", 1.3),
        (21, "21 EMA", "#a78bfa", 1.7),
    ]:
        fig.add_trace(go.Scatter(x=sub.index, y=close.ewm(span=span, adjust=False).mean(), name=name, line=dict(color=col, width=width)), row=1, col=1)
    for win, name, col in [(50, "50 SMA", "#f59e0b"), (200, "200 SMA", "#f97316")]:
        s = df_d["Close"].rolling(win).mean().reindex(sub.index)
        if s.notna().any():
            fig.add_trace(go.Scatter(x=sub.index, y=s, name=name, line=dict(color=col, width=1.8, dash="dash" if win == 200 else "solid")), row=1, col=1)

    vol = sub["Volume"].fillna(0.0)
    cols = ["#10b981" if c >= o else "#ef4444" for o, c in zip(sub["Open"], close)]
    fig.add_trace(go.Bar(x=sub.index, y=vol, name="Volume", marker_color=cols), row=2, col=1)

    if show_rs and not df_bm.empty:
        bm = df_bm["Close"].reindex(sub.index).ffill()
        rs = (close / close.iloc[0]) / (bm / bm.iloc[0]) * 100.0
        fig.add_trace(go.Scatter(x=sub.index, y=rs, name=f"RS vs {a.benchmark}", line=dict(color="#34d399", width=1.6)), row=3, col=1)

    fig.update_layout(
        title=f"{a.ticker} — Daily Primary (Venu EMAs/SMAs, Accumulation & RS)",
        template="plotly_dark", height=580, xaxis_rangeslider_visible=False,
    )
    return fig


def build_venu_weekly_chart(df_w: pd.DataFrame, ticker: str) -> go.Figure:
    sub = df_w.tail(156).copy()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.76, 0.24], vertical_spacing=0.05)
    fig.add_trace(
        go.Candlestick(
            x=sub.index, open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"],
            name="Weekly", increasing_line_color="#10b981", decreasing_line_color="#ef4444",
        ),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=sub.index, y=sub["Close"].ewm(span=21, adjust=False).mean(), name="W 21 EMA", line=dict(color="#a78bfa", width=1.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sub.index, y=df_w["Close"].rolling(50).mean().reindex(sub.index), name="W 50 SMA", line=dict(color="#f59e0b", width=1.6)), row=1, col=1)
    w200 = df_w["Close"].rolling(200).mean().reindex(sub.index)
    if w200.notna().any():
        fig.add_trace(go.Scatter(x=sub.index, y=w200, name="200 WMA", line=dict(color="#f97316", width=2.0, dash="dash")), row=1, col=1)
    fig.add_trace(go.Bar(x=sub.index, y=sub["Volume"].fillna(0.0), name="Weekly Vol", marker_color="#64748b"), row=2, col=1)
    fig.update_layout(
        title=f"{ticker} — Weekly Secondary (Structure & 200 WMA)",
        template="plotly_dark", height=580, xaxis_rangeslider_visible=False,
    )
    return fig


def render_venu_dashboard(ticker: str, benchmark: str = "QQQ", show_rs: bool = True, thesis_note: str = "") -> None:
    st.title(f"Venu Framework — {ticker.upper()}")
    st.caption("Educational recreation of a research-driven position trading framework. Not financial advice.")

    df_d = load_venu_ohlcv(ticker, "2y", "1d")
    df_w = load_venu_ohlcv(ticker, "max", "1wk")
    df_bm = load_venu_ohlcv(benchmark, "2y", "1d")

    if df_d.empty or len(df_d) < 50:
        st.error(f"Could not load sufficient daily data for {ticker.upper()}.")
        return

    a = analyze_venu(ticker, df_d, df_bm, benchmark)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Last Close", f"${a.last_close:,.2f}", f"{a.chg_pct:+.2f}%")
    k2.metric("Setup Grade", f"{a.grade} ({a.score}/{a.max_score})")
    k3.metric("Stage", a.stage_label)
    k4.metric("Accumulation Ratio", f"{a.acc_ratio:.2f}x", f"RVol {a.rvol:.2f}x")
    k5.metric(f"RS vs {benchmark} (3M)", f"{a.rs_3m_pct:+.1f}%", f"6M {a.rs_6m_pct:+.1f}%")

    left, right = st.columns([1.25, 1.0])
    with left:
        st.subheader("Actionable Position Plan")
        st.write(f"- **Entry Zone ({a.entry_mode}):** `${a.entry_low:,.2f}` – `${a.entry_high:,.2f}`")
        st.write(f"- **Stop / Invalidation:** `${a.stop_loss:,.2f}`")
        st.write(f"- **Targets:** T1 `${a.target_1:,.2f}` (`{a.rr_t1:.1f}R`) | T2 `${a.target_2:,.2f}`")
        st.write(f"- **Position Sizing:** {a.pos_size_note}")
        st.write(f"- **Horizon & Portfolio Role:** {a.horizon_note}")
        st.write(f"- **Market Context:** {a.market_note}")
        if thesis_note.strip():
            st.write(f"- **Theme / Leadership Note:** {thesis_note.strip()}")
    with right:
        st.subheader("Setup Evaluation & Fundamental Check")
        for label, ok in a.checks.items():
            st.checkbox(label, value=ok, disabled=True, key=f"venu_chk_{a.ticker}_{label}")
        st.markdown("**Fundamental Quick Check**")
        for k, v in a.fund_summary.items():
            st.write(f"- **{k}:** {v}")

    c1, c2 = st.columns([1.3, 1.0])
    with c1:
        st.plotly_chart(build_venu_daily_chart(df_d, df_bm, a, show_rs), width="stretch", config={"displaylogo": False})
    with c2:
        if not df_w.empty:
            st.plotly_chart(build_venu_weekly_chart(df_w, a.ticker), width="stretch", config={"displaylogo": False})

    st.subheader("Key Levels Table")
    st.dataframe(pd.DataFrame(a.levels), width="stretch", hide_index=True)
