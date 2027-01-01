"""
Shared DiCarlo-style Multi-Timeframe (M -> W -> D) proxies for stockanalysis.
Educational mechanical recreation; not financial advice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf


@dataclass
class DiCarloTFMetrics:
    timeframe: str
    last_close: float
    bx_value: float
    bx_green: bool
    bx_rising: bool
    smb_mid: float
    smb_upper: float
    smb_lower: float
    smb_green: bool
    poc: float
    discount_low: float
    discount_high: float
    in_discount: bool
    swing_high: float
    swing_low: float


@st.cache_data(ttl=900, show_spinner=False)
def fetch_dicarlo_ohlcv(ticker: str, period: str, interval: str) -> pd.DataFrame:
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


def _rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / length, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / length, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def compute_bx_trender_proxy(close: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
    if close.index.has_duplicates:
        close = close[~close.index.duplicated(keep="last")].sort_index()
    fast_rsi = _rsi(close, 12)
    slow_rsi = _rsi(close, 26)
    mom_spread = (fast_rsi - slow_rsi) * 1.4
    ema_slope = close.pct_change(5).fillna(0.0) * 250.0
    bx_osc = (0.70 * mom_spread + 0.30 * ema_slope).ewm(span=4, adjust=False).mean()

    ema_fast = close.ewm(span=13, adjust=False).mean()
    ema_slow = close.ewm(span=34, adjust=False).mean()
    bx_green = (bx_osc >= 0) & (ema_fast >= ema_slow)
    bx_rising = bx_osc.diff().fillna(0.0) >= 0
    return bx_osc, bx_green, bx_rising


def compute_smart_money_band(
    df: pd.DataFrame, band_len: int = 21, atr_mult: float = 1.6
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    if df.index.has_duplicates:
        df = df[~df.index.duplicated(keep="last")].sort_index()
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(span=14, adjust=False).mean()

    mid = close.ewm(span=band_len, adjust=False).mean()
    atr_vals = atr.reindex(mid.index).to_numpy()
    upper = pd.Series(mid.to_numpy() + atr_mult * atr_vals, index=mid.index)
    lower = pd.Series(mid.to_numpy() - atr_mult * atr_vals, index=mid.index)

    regimes: List[bool] = []
    curr = bool(close.iloc[-1] >= mid.iloc[-1]) if len(close) else True
    for c, u, l in zip(close, upper, lower):
        if c > u:
            curr = True
        elif c < l:
            curr = False
        regimes.append(curr)
    smb_green = pd.Series(regimes, index=df.index, dtype=bool)
    return mid, upper, lower, smb_green


def compute_volume_profile_poc(
    df: pd.DataFrame, bins: int = 36, lookback: int = 120
) -> Tuple[float, np.ndarray, np.ndarray]:
    sub = df.tail(min(lookback, len(df)))
    lo, hi = float(sub["Low"].min()), float(sub["High"].max())
    if hi <= lo:
        px = float(sub["Close"].iloc[-1])
        return px, np.array([px]), np.array([0.0])

    edges = np.linspace(lo, hi, bins + 1)
    hist = np.zeros(bins, dtype=float)
    typical = ((sub["High"] + sub["Low"] + sub["Close"]) / 3.0).to_numpy()
    vols = sub["Volume"].fillna(0.0).to_numpy() if "Volume" in sub else np.ones(len(sub))

    idx = np.clip(np.digitize(typical, edges) - 1, 0, bins - 1)
    for b, v in zip(idx, vols):
        hist[b] += float(v)

    poc_idx = int(np.argmax(hist))
    poc_price = float(0.5 * (edges[poc_idx] + edges[poc_idx + 1]))
    centers = 0.5 * (edges[:-1] + edges[1:])
    return poc_price, centers, hist


def analyze_dicarlo_tf(timeframe: str, df: pd.DataFrame, lookback_swings: int) -> DiCarloTFMetrics:
    close = df["Close"]
    bx_osc, bx_green, bx_rising = compute_bx_trender_proxy(close)
    smb_mid, smb_upper, smb_lower, smb_green = compute_smart_money_band(df)
    poc, _, _ = compute_volume_profile_poc(df)

    win = df.tail(min(lookback_swings, len(df)))
    swing_high = float(win["High"].max())
    swing_low = float(win["Low"].min())
    rng = max(swing_high - swing_low, 1e-6)

    discount_low = min(swing_low, float(smb_lower.iloc[-1]))
    discount_high = swing_low + 0.382 * rng
    last_close = float(close.iloc[-1])
    in_discount = last_close <= max(discount_high, float(smb_mid.iloc[-1]))

    return DiCarloTFMetrics(
        timeframe=timeframe,
        last_close=last_close,
        bx_value=float(bx_osc.iloc[-1]),
        bx_green=bool(bx_green.iloc[-1]),
        bx_rising=bool(bx_rising.iloc[-1]),
        smb_mid=float(smb_mid.iloc[-1]),
        smb_upper=float(smb_upper.iloc[-1]),
        smb_lower=float(smb_lower.iloc[-1]),
        smb_green=bool(smb_green.iloc[-1]),
        poc=poc,
        discount_low=discount_low,
        discount_high=discount_high,
        in_discount=in_discount,
        swing_high=swing_high,
        swing_low=swing_low,
    )


def evaluate_dicarlo_rules(
    m: DiCarloTFMetrics, w: DiCarloTFMetrics, d: DiCarloTFMetrics
) -> Dict[str, object]:
    checks = {
        "Monthly BX Trender Green (Macro Bull)": m.bx_green,
        "Monthly Smart Money Band Green": m.smb_green,
        "Weekly BX Trender Green": w.bx_green,
        "Weekly Smart Money Band Green": w.smb_green,
        "Daily BX Trender Green": d.bx_green,
        "In Discount / Smart Money Zone (W/D)": (w.in_discount or d.in_discount),
    }
    score = sum(
        int(x)
        for x in (
            m.bx_green, m.smb_green,
            w.bx_green, w.smb_green,
            d.bx_green, d.smb_green,
        )
    )
    macro_bull = m.bx_green and m.smb_green

    if macro_bull and score >= 5 and (w.in_discount or d.in_discount or d.last_close <= w.poc * 1.03):
        action = "Strong Long"
        horizon = "12–24 months (hold while Monthly & Weekly SMB stay green)"
    elif macro_bull and score >= 3:
        action = "Watch"
        horizon = "3–12 months (wait for pullback into W/D discount or POC)"
    elif not macro_bull and (w.bx_green or d.bx_green):
        action = "Reduce"
        horizon = "Weeks / tactical (trim into strength while Monthly is red)"
    else:
        action = "Avoid"
        horizon = "Flat / cash preservation until Monthly flips green"

    entry_low = min(d.discount_low, w.poc * 0.98)
    entry_high = max(min(d.discount_high, d.smb_mid), w.poc)
    if entry_low > entry_high:
        entry_low, entry_high = entry_high * 0.97, entry_low

    stop_level = round(min(d.smb_lower * 0.985, w.smb_lower * 0.97), 2)
    target_low = round(max(d.swing_high, w.poc * 1.05), 2)
    target_high = round(max(w.swing_high, m.swing_high * 0.95), 2)
    if target_high < target_low:
        target_high = round(target_low * 1.12, 2)

    return {
        "checks": checks,
        "score": score,
        "macro_bull": macro_bull,
        "action": action,
        "horizon": horizon,
        "entry_low": round(entry_low, 2),
        "entry_high": round(entry_high, 2),
        "stop_level": stop_level,
        "target_low": target_low,
        "target_high": target_high,
    }


def build_dicarlo_chart(df: pd.DataFrame, metrics: DiCarloTFMetrics, title: str) -> go.Figure:
    sub = df.tail(140)
    bx_osc, bx_green, _ = compute_bx_trender_proxy(df["Close"])
    _, smb_upper, smb_lower, smb_green = compute_smart_money_band(df)
    poc, centers, hist = compute_volume_profile_poc(df)

    bx_sub = bx_osc.reindex(sub.index)
    bx_g_sub = bx_green.reindex(sub.index)
    smb_u_sub = smb_upper.reindex(sub.index)
    smb_l_sub = smb_lower.reindex(sub.index)
    smb_g_sub = smb_green.reindex(sub.index)

    fig = make_subplots(
        rows=2,
        cols=2,
        shared_xaxes=True,
        column_widths=[0.84, 0.16],
        row_heights=[0.74, 0.26],
        horizontal_spacing=0.02,
        vertical_spacing=0.05,
    )
    fig.add_trace(
        go.Candlestick(
            x=sub.index, open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"],
            name=f"{metrics.timeframe} Price",
            increasing_line_color="#10b981", decreasing_line_color="#ef4444",
        ),
        row=1, col=1,
    )
    band_color = "rgba(16, 185, 129, 0.14)" if smb_g_sub.iloc[-1] else "rgba(239, 68, 68, 0.14)"
    band_line = "#10b981" if smb_g_sub.iloc[-1] else "#ef4444"
    fig.add_trace(
        go.Scatter(x=sub.index, y=smb_u_sub, name="SMB Upper", line=dict(color=band_line, width=1, dash="dot")),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sub.index, y=smb_l_sub, name="SMB Lower",
            line=dict(color=band_line, width=1.2), fill="tonexty", fillcolor=band_color,
        ),
        row=1, col=1,
    )
    fig.add_hrect(
        y0=metrics.discount_low, y1=metrics.discount_high,
        fillcolor="rgba(59, 130, 246, 0.12)", line_width=0, row=1, col=1,
    )
    fig.add_hline(
        y=poc, line_dash="dash", line_color="#f59e0b",
        annotation_text=f"POC {poc:.2f}", annotation_position="top left", row=1, col=1,
    )
    fig.add_trace(
        go.Bar(x=hist, y=centers, orientation="h", marker_color="rgba(148, 163, 184, 0.45)", showlegend=False),
        row=1, col=2,
    )
    fig.add_trace(
        go.Bar(
            x=sub.index, y=bx_sub,
            marker_color=["#10b981" if g else "#ef4444" for g in bx_g_sub],
            name="BX Trender (Proxy)",
        ),
        row=2, col=1,
    )
    fig.update_layout(
        title=title, template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#0b0f17",
        height=520, xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.08, x=0),
    )
    return fig


def render_dicarlo_panel(ticker: str) -> None:
    st.markdown("### DiCarlo MTF System (Monthly → Weekly → Daily)")
    st.caption("Educational mechanical system recreation. Not financial advice.")

    df_m = fetch_dicarlo_ohlcv(ticker, "max", "1mo")
    df_w = fetch_dicarlo_ohlcv(ticker, "10y", "1wk")
    df_d = fetch_dicarlo_ohlcv(ticker, "2y", "1d")

    if df_m.empty or df_w.empty or df_d.empty or len(df_d) < 30:
        st.warning(f"Insufficient M/W/D data for {ticker}.")
        return

    m = analyze_dicarlo_tf("Monthly", df_m, 18)
    w = analyze_dicarlo_tf("Weekly", df_w, 26)
    d = analyze_dicarlo_tf("Daily", df_d, 40)
    plan = evaluate_dicarlo_rules(m, w, d)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Alignment Score", f"{plan['score']} / 6")
    k2.metric("Monthly Macro", "BULL" if plan["macro_bull"] else "CAUTION/RED")
    k3.metric("Suggested Action", str(plan["action"]))
    k4.metric("Daily Close", f"${d.last_close:,.2f}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Analysis Panel**")
        st.write(f"- Monthly BX / SMB: `{'Green' if plan['macro_bull'] else 'Red/Mixed'}` (BX `{m.bx_value:+.1f}`)")
        st.write(f"- Discount / Smart Money Zone: `{'Yes' if (w.in_discount or d.in_discount) else 'No'}`")
        st.write(f"- M/W/D Breakdown: M={int(m.bx_green)+int(m.smb_green)}/2, W={int(w.bx_green)+int(w.smb_green)}/2, D={int(d.bx_green)+int(d.smb_green)}/2")
    with right:
        st.markdown("**Entry & Exit Rules**")
        st.write(f"- Ideal Entry Zone: `${plan['entry_low']:,.2f}` – `${plan['entry_high']:,.2f}`")
        st.write(f"- Invalidation / Stop: `${plan['stop_level']:,.2f}` (or D/W SMB red flip)")
        st.write(f"- Target Zone: `${plan['target_low']:,.2f}` – `${plan['target_high']:,.2f}`")
        st.write(f"- Holding Horizon: {plan['horizon']}")

    layout = st.radio("MTF Chart Layout", ["Tabbed", "Side-by-Side"], horizontal=True, key=f"dicarlo_layout_{ticker}")
    figs = [
        (df_m, m, f"{ticker} Monthly"),
        (df_w, w, f"{ticker} Weekly"),
        (df_d, d, f"{ticker} Daily"),
    ]
    if layout == "Tabbed":
        tm, tw, td = st.tabs(["Monthly", "Weekly", "Daily"])
        for tab, (df_tf, met, lbl) in zip((tm, tw, td), figs):
            with tab:
                st.plotly_chart(build_dicarlo_chart(df_tf, met, lbl), width="stretch", config={"displaylogo": False})
    else:
        cols = st.columns(3)
        for col, (df_tf, met, lbl) in zip(cols, figs):
            with col:
                st.plotly_chart(build_dicarlo_chart(df_tf, met, lbl), width="stretch", config={"displaylogo": False})

    tbl_col, chk_col = st.columns([1.3, 1.0])
    with tbl_col:
        px = d.last_close
        rows = [
            {"TF": "Monthly", "Level": "SMB Mid", "Price": f"${m.smb_mid:,.2f}", "Dist": f"{(px/m.smb_mid-1)*100:+.1f}%"},
            {"TF": "Monthly", "Level": "POC", "Price": f"${m.poc:,.2f}", "Dist": f"{(px/m.poc-1)*100:+.1f}%"},
            {"TF": "Weekly", "Level": "Discount High", "Price": f"${w.discount_high:,.2f}", "Dist": f"{(px/w.discount_high-1)*100:+.1f}%"},
            {"TF": "Weekly", "Level": "POC", "Price": f"${w.poc:,.2f}", "Dist": f"{(px/w.poc-1)*100:+.1f}%"},
            {"TF": "Daily", "Level": "SMB Lower", "Price": f"${d.smb_lower:,.2f}", "Dist": f"{(px/d.smb_lower-1)*100:+.1f}%"},
            {"TF": "Daily", "Level": "POC", "Price": f"${d.poc:,.2f}", "Dist": f"{(px/d.poc-1)*100:+.1f}%"},
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    with chk_col:
        for label, passed in plan["checks"].items():
            st.checkbox(label, value=bool(passed), disabled=True, key=f"chk_{ticker}_{label}")
