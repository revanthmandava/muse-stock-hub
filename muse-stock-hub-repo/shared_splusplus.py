"""
Shared S++ Collective / First Fellow-style swing & AVWAP module for stockanalysis.
Educational recreation of a rules-based swing system. Not financial advice.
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
class SPlusAnalysis:
    ticker: str
    benchmark: str
    last_close: float
    chg_pct: float
    ema9: float
    ema21: float
    sma50: float
    sma200: float
    sma50_rising: bool
    power_trend: bool
    rvol: float
    acc_ratio: float
    rs_3m_pct: float
    rs_6m_pct: float
    rs_leader: bool
    stage_label: str
    avwaps: Dict[str, Optional[float]]
    holding_avwap_key: str
    holding_avwap: bool
    swing_high_20: float
    swing_low_20: float
    high_52w: float
    atr14: float
    score: int
    max_score: int
    grade: str
    scanner_pass: bool
    reasons: List[str]
    checklist: Dict[str, bool]
    entry_low: float
    entry_high: float
    stop_loss: float
    target_1: float
    target_2: float
    rr_t1: float
    rr_t2: float
    holding_style: str


@st.cache_data(ttl=900, show_spinner=False)
def load_splus_ohlcv(symbol: str, period: str, interval: str) -> pd.DataFrame:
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


def compute_splus_avwap(df: pd.DataFrame, anchor_ts: Optional[pd.Timestamp]) -> pd.Series:
    if df.empty or "Volume" not in df.columns or anchor_ts is None:
        return pd.Series(index=df.index, dtype=float)
    sub = df.loc[df.index >= anchor_ts]
    if len(sub) < 2:
        return pd.Series(index=df.index, dtype=float)
    typical = (sub["High"] + sub["Low"] + sub["Close"]) / 3.0
    vol = sub["Volume"].fillna(0.0).clip(lower=0.0)
    cum_vol = vol.cumsum().replace(0.0, np.nan)
    return ((typical * vol).cumsum() / cum_vol).reindex(df.index)


def _atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(span=length, adjust=False).mean()


def _detect_stage(close: pd.Series, sma50: pd.Series, sma200: pd.Series) -> str:
    c = float(close.iloc[-1])
    s50 = float(sma50.iloc[-1]) if not np.isnan(sma50.iloc[-1]) else c
    s200 = float(sma200.iloc[-1]) if not np.isnan(sma200.iloc[-1]) else s50
    slope50 = float(sma50.iloc[-1] - sma50.iloc[-10]) if len(sma50) >= 10 else 0.0
    slope200 = float(sma200.iloc[-1] - sma200.iloc[-20]) if len(sma200) >= 20 else 0.0

    if c > s50 and s50 >= s200 and slope50 > 0 and slope200 >= 0:
        return "Stage 2 (Uptrend)"
    if abs(c - s200) / max(s200, 1e-6) < 0.06 and abs(slope200) < s200 * 0.015:
        return "Stage 1 (Base)"
    if c < s200 and slope200 < 0:
        return "Stage 4 (Decline)"
    return "Stage 3 (Transition)"


def analyze_splus_setup(
    ticker: str,
    df_d: pd.DataFrame,
    df_bm: pd.DataFrame,
    benchmark: str = "QQQ",
    custom_anchor: Optional[pd.Timestamp] = None,
) -> SPlusAnalysis:
    close = df_d["Close"].astype(float)
    vol = df_d["Volume"].fillna(0.0).astype(float) if "Volume" in df_d else pd.Series(0.0, index=df_d.index)

    ema9_s = close.ewm(span=9, adjust=False).mean()
    ema21_s = close.ewm(span=21, adjust=False).mean()
    sma50_s = close.rolling(50).mean()
    sma200_s = close.rolling(200).mean()
    atr_s = _atr(df_d, 14)

    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) > 1 else last_close
    chg_pct = ((last_close / prev_close) - 1.0) * 100.0 if prev_close else 0.0

    ema9 = float(ema9_s.iloc[-1])
    ema21 = float(ema21_s.iloc[-1])
    sma50 = float(sma50_s.iloc[-1]) if not np.isnan(sma50_s.iloc[-1]) else last_close
    sma200 = float(sma200_s.iloc[-1]) if not np.isnan(sma200_s.iloc[-1]) else sma50
    atr14 = float(atr_s.iloc[-1]) if not np.isnan(atr_s.iloc[-1]) else last_close * 0.02

    sma50_rising = bool(len(sma50_s) >= 11 and sma50_s.iloc[-1] > sma50_s.iloc[-10])
    power_trend = bool((ema21 > sma50) and sma50_rising and (last_close >= ema21))

    avg_vol20 = float(vol.tail(21).iloc[:-1].mean()) if len(vol) > 1 else float(vol.mean())
    rvol = float(vol.iloc[-1] / avg_vol20) if avg_vol20 > 0 else 1.0

    win = df_d.tail(20)
    rets = win["Close"].pct_change().fillna(0.0)
    up_vol = float(win.loc[rets > 0, "Volume"].sum()) if "Volume" in win else 0.0
    dn_vol = float(win.loc[rets < 0, "Volume"].sum()) if "Volume" in win else 0.0
    acc_ratio = (up_vol / dn_vol) if dn_vol > 0 else (2.0 if up_vol > 0 else 1.0)

    rs_3m_pct, rs_6m_pct = 0.0, 0.0
    if not df_bm.empty:
        c_ser = close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close
        bm_raw = df_bm["Close"].iloc[:, 0] if isinstance(df_bm["Close"], pd.DataFrame) else df_bm["Close"]
        bm_close = bm_raw.astype(float).reindex(c_ser.index).ffill()
        if len(c_ser) > 63 and len(bm_close) > 63:
            c63, b63, b1 = float(c_ser.iloc[-63]), float(bm_close.iloc[-63]), float(bm_close.iloc[-1])
            if b63 > 0 and c63 > 0 and not np.isnan(b63) and not np.isnan(c63) and not np.isnan(b1):
                rs_3m_pct = ((last_close / c63) - (b1 / b63)) * 100.0
        if len(c_ser) > 126 and len(bm_close) > 126:
            c126, b126, b1 = float(c_ser.iloc[-126]), float(bm_close.iloc[-126]), float(bm_close.iloc[-1])
            if b126 > 0 and c126 > 0 and not np.isnan(b126) and not np.isnan(c126) and not np.isnan(b1):
                rs_6m_pct = ((last_close / c126) - (b1 / b126)) * 100.0
    rs_leader = bool(rs_3m_pct > 0 and rs_6m_pct >= -2.0)

    stage_label = _detect_stage(close, sma50_s, sma200_s)

    look_252 = df_d.tail(min(252, len(df_d)))
    high_52w = float(look_252["High"].max())
    hi_52w_ts = look_252["High"].idxmax()
    lo_52w_ts = look_252["Low"].idxmin()
    win_60 = df_d.tail(min(60, len(df_d)))
    swing_low_ts = win_60["Low"].idxmin()
    swing_high_20 = float(df_d.tail(min(20, len(df_d)))["High"].max())
    swing_low_20 = float(df_d.tail(min(20, len(df_d)))["Low"].min())
    ytd_ts = pd.Timestamp(year=df_d.index[-1].year, month=1, day=1)

    anchors = {
        "AVWAP YTD": ytd_ts,
        "AVWAP 52W High": hi_52w_ts,
        "AVWAP 52W Low": lo_52w_ts,
        "AVWAP Swing Low": swing_low_ts,
        "AVWAP Custom": custom_anchor,
    }
    avwaps: Dict[str, Optional[float]] = {}
    for label, ts in anchors.items():
        if ts is None:
            continue
        s = compute_splus_avwap(df_d, ts).dropna()
        avwaps[label] = float(s.iloc[-1]) if not s.empty else None

    valid_avwaps = {k: v for k, v in avwaps.items() if v is not None}
    if valid_avwaps:
        holding_avwap_key = max(valid_avwaps.keys(), key=lambda k: valid_avwaps[k])
        holding_avwap = bool(last_close >= valid_avwaps[holding_avwap_key] * 0.99)
    else:
        holding_avwap_key = "None"
        holding_avwap = False

    checklist = {
        "Price above 9 EMA & 21 EMA": (last_close > ema9) and (last_close > ema21),
        "Power Trend (21 EMA > 50 MA & 50 MA rising)": power_trend,
        "Holding Key Anchored VWAP": holding_avwap,
        "Volume Accumulation (Up/Down >= 1.15x)": acc_ratio >= 1.15,
        "Stage 2 Uptrend or Stage 1 Base": stage_label.startswith("Stage 2") or stage_label.startswith("Stage 1"),
        "Relative Strength vs Benchmark (3M > 0%)": rs_leader,
    }
    score = sum(int(v) for v in checklist.values())
    max_score = len(checklist)

    if score >= 6 and rvol >= 1.0:
        grade = "A+"
    elif score >= 5:
        grade = "A"
    elif score >= 3:
        grade = "B"
    else:
        grade = "Avoid"

    scanner_pass = grade in ("A+", "A") and (last_close >= ema21 * 0.98)

    reasons = [
        "Power Trend active (21 EMA > 50 MA, rising 50 MA)." if power_trend else "Power Trend incomplete; wait for 21 EMA reclaim.",
        f"Holding {holding_avwap_key} (${valid_avwaps[holding_avwap_key]:.2f})." if (holding_avwap and holding_avwap_key != "None") else "Below primary AVWAP support.",
        f"20d up/down volume ratio: {acc_ratio:.2f}x ({'accumulation' if acc_ratio >= 1.15 else 'distribution/churn'}).",
        f"3M RS vs {benchmark}: {rs_3m_pct:+.1f}%.",
    ]

    anchor_ref = valid_avwaps.get(holding_avwap_key, ema21)
    entry_low = round(min(ema21, anchor_ref) * 0.995, 2)
    entry_high = round(max(ema9, min(last_close, ema21 * 1.015)), 2)
    if entry_low > entry_high:
        entry_low, entry_high = round(entry_high * 0.98, 2), round(entry_low, 2)

    stop_loss = round(min(ema21 * 0.965, swing_low_20 * 0.99, last_close - 1.5 * atr14), 2)
    mid_entry = 0.5 * (entry_low + entry_high)
    risk = max(mid_entry - stop_loss, atr14 * 0.5, 0.01)
    target_1 = round(max(swing_high_20, mid_entry + 2.0 * risk), 2)
    target_2 = round(max(high_52w * 0.99, target_1 + 1.5 * risk), 2)
    rr_t1 = round((target_1 - mid_entry) / risk, 2)
    rr_t2 = round((target_2 - mid_entry) / risk, 2)

    holding_style = (
        "Swing shares (core + 9/21 EMA retest add); liquid calls/spreads only if IV is reasonable."
        if grade in ("A+", "A")
        else "Watchlist / alert only; avoid full swing size until Power Trend & AVWAP align."
    )

    return SPlusAnalysis(
        ticker=ticker,
        benchmark=benchmark,
        last_close=last_close,
        chg_pct=chg_pct,
        ema9=ema9,
        ema21=ema21,
        sma50=sma50,
        sma200=sma200,
        sma50_rising=sma50_rising,
        power_trend=power_trend,
        rvol=rvol,
        acc_ratio=acc_ratio,
        rs_3m_pct=rs_3m_pct,
        rs_6m_pct=rs_6m_pct,
        rs_leader=rs_leader,
        stage_label=stage_label,
        avwaps=avwaps,
        holding_avwap_key=holding_avwap_key,
        holding_avwap=holding_avwap,
        swing_high_20=swing_high_20,
        swing_low_20=swing_low_20,
        high_52w=high_52w,
        atr14=atr14,
        score=score,
        max_score=max_score,
        grade=grade,
        scanner_pass=scanner_pass,
        reasons=reasons,
        checklist=checklist,
        entry_low=entry_low,
        entry_high=entry_high,
        stop_loss=stop_loss,
        target_1=target_1,
        target_2=target_2,
        rr_t1=rr_t1,
        rr_t2=rr_t2,
        holding_style=holding_style,
    )


def build_splus_daily_chart(df_d: pd.DataFrame, df_bm: pd.DataFrame, a: SPlusAnalysis) -> go.Figure:
    sub = df_d.tail(180).copy()
    close = sub["Close"]
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    sma50 = df_d["Close"].rolling(50).mean().reindex(sub.index)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.05)
    fig.add_trace(
        go.Candlestick(
            x=sub.index, open=sub["Open"], high=sub["High"], low=sub["Low"], close=close,
            name="Daily Price", increasing_line_color="#10b981", decreasing_line_color="#ef4444",
        ),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=sub.index, y=ema9, name="9 EMA", line=dict(color="#38bdf8", width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sub.index, y=ema21, name="21 EMA", line=dict(color="#a78bfa", width=1.8)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sub.index, y=sma50, name="50 MA", line=dict(color="#f59e0b", width=1.8)), row=1, col=1)

    anchors = {
        "AVWAP YTD": pd.Timestamp(year=df_d.index[-1].year, month=1, day=1),
        "AVWAP 52W High": df_d.tail(min(252, len(df_d)))["High"].idxmax(),
        "AVWAP Swing Low": df_d.tail(min(60, len(df_d)))["Low"].idxmin(),
    }
    for k, ts in anchors.items():
        if k in a.avwaps and a.avwaps[k] is not None:
            s = compute_splus_avwap(df_d, ts).reindex(sub.index)
            fig.add_trace(go.Scatter(x=sub.index, y=s, name=k, line=dict(width=1.4, dash="dash")), row=1, col=1)

    fig.add_hline(y=a.stop_loss, line_color="#ef4444", line_dash="dot", annotation_text=f"Stop {a.stop_loss:.2f}", row=1, col=1)
    fig.add_hline(y=a.target_1, line_color="#10b981", line_dash="dash", annotation_text=f"T1 {a.target_1:.2f}", row=1, col=1)
    fig.add_trace(go.Bar(x=sub.index, y=sub["Volume"].fillna(0.0), name="Volume", marker_color="#475569"), row=2, col=1)
    fig.update_layout(
        title=f"{a.ticker} — S++ Daily (Power Trend & AVWAPs)",
        template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0b0f17",
        height=520, xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.08, x=0),
    )
    return fig


def build_splus_weekly_chart(df_w: pd.DataFrame, ticker: str) -> go.Figure:
    sub = df_w.tail(120).copy()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.76, 0.24], vertical_spacing=0.05)
    fig.add_trace(
        go.Candlestick(
            x=sub.index, open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"],
            name="Weekly", increasing_line_color="#10b981", decreasing_line_color="#ef4444",
        ),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=sub.index, y=sub["Close"].ewm(span=21, adjust=False).mean(), name="W 21 EMA", line=dict(color="#a78bfa", width=1.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sub.index, y=df_w["Close"].rolling(50).mean().reindex(sub.index), name="W 50 MA", line=dict(color="#f59e0b", width=1.6)), row=1, col=1)
    fig.add_trace(go.Bar(x=sub.index, y=sub["Volume"].fillna(0.0), name="W Vol", marker_color="#64748b"), row=2, col=1)
    fig.update_layout(
        title=f"{ticker} — Weekly Secondary",
        template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0b0f17",
        height=520, xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.08, x=0),
    )
    return fig


def render_splus_panel(ticker: str, benchmark: str = "QQQ") -> None:
    st.markdown("### S++ Swing & AVWAP Scanner (First Fellow Style)")
    st.caption("Educational recreation of a rules-based swing system. Not financial advice.")

    df_d = load_splus_ohlcv(ticker, "2y", "1d")
    df_w = load_splus_ohlcv(ticker, "5y", "1wk")
    df_bm = load_splus_ohlcv(benchmark, "2y", "1d")

    if df_d.empty or len(df_d) < 60:
        st.warning(f"Insufficient daily data for {ticker}.")
        return

    a = analyze_splus_setup(ticker, df_d, df_bm, benchmark=benchmark)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Last Close", f"${a.last_close:,.2f}", f"{a.chg_pct:+.2f}%")
    k2.metric("Setup Grade", f"{a.grade} ({a.score}/{a.max_score})")
    k3.metric("RVol", f"{a.rvol:.2f}x", f"Acc {a.acc_ratio:.2f}x")
    k4.metric(f"RS vs {benchmark}", f"{a.rs_3m_pct:+.1f}%")
    k5.metric("Stage", a.stage_label)

    left, right = st.columns([1.2, 1.0])
    with left:
        st.markdown("**Actionable Plan**")
        st.write(f"- Entry Zone: `${a.entry_low:,.2f}` – `${a.entry_high:,.2f}`")
        st.write(f"- Stop Loss: `${a.stop_loss:,.2f}`")
        st.write(f"- Targets: T1 `${a.target_1:,.2f}` (`{a.rr_t1:.1f}R`) | T2 `${a.target_2:,.2f}` (`{a.rr_t2:.1f}R`)")
        st.write(f"- Holding Style: {a.holding_style}")
        for r in a.reasons:
            st.write(f"- {r}")
    with right:
        st.markdown("**Evening Scanner Checklist**")
        st.write("Verdict: **PASS**" if a.scanner_pass else "Verdict: **NO-PASS**")
        for label, ok in a.checklist.items():
            st.checkbox(label, value=ok, disabled=True, key=f"splus_{ticker}_{label}")

    c1, c2 = st.columns([1.3, 1.0])
    with c1:
        st.plotly_chart(build_splus_daily_chart(df_d, df_bm, a), width="stretch", config={"displaylogo": False})
    with c2:
        if not df_w.empty:
            st.plotly_chart(build_splus_weekly_chart(df_w, ticker), width="stretch", config={"displaylogo": False})

    px = a.last_close
    rows = [
        {"Level": "9 EMA", "Price": f"${a.ema9:,.2f}", "vs Close": f"{(px/a.ema9-1)*100:+.1f}%"},
        {"Level": "21 EMA", "Price": f"${a.ema21:,.2f}", "vs Close": f"{(px/a.ema21-1)*100:+.1f}%"},
        {"Level": "50 MA", "Price": f"${a.sma50:,.2f}", "vs Close": f"{(px/a.sma50-1)*100:+.1f}%"},
        {"Level": "200 MA", "Price": f"${a.sma200:,.2f}", "vs Close": f"{(px/a.sma200-1)*100:+.1f}%"},
        {"Level": "20D High", "Price": f"${a.swing_high_20:,.2f}", "vs Close": f"{(px/a.swing_high_20-1)*100:+.1f}%"},
        {"Level": "20D Low", "Price": f"${a.swing_low_20:,.2f}", "vs Close": f"{(px/a.swing_low_20-1)*100:+.1f}%"},
    ]
    for k, v in a.avwaps.items():
        if v is not None:
            rows.append({"Level": k, "Price": f"${v:,.2f}", "vs Close": f"{(px/v-1)*100:+.1f}%"})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
