"""
Han Akamatsu (@Han_Akamatsu) — Technical Analysis + Gamma & Dealer Positioning Dashboard
----------------------------------------------------------------------------------------
Core Philosophy:
  - Asymmetric equity setups at key options-derived dealer positioning inflections.
  - Max Gamma / Gamma Magnet, Call Wall (resistance), Put Wall (support), Gamma Flip.
  - Price action: HH/HL structure, flags/pennants, volume contraction during consolidation.
  - Conditional execution: If X breaks -> target Y. If rejected -> target Z.

Disclaimer: Educational recreation only. Not financial advice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf


# ---------------------------------------------------------------------------
# Black-Scholes Gamma Approximation (for Dealer Positioning Exposure)
# ---------------------------------------------------------------------------
def _bs_gamma(spot: float, strike: float, t_years: float, iv: float) -> float:
    if spot <= 0 or strike <= 0 or t_years <= 1e-5 or iv <= 1e-4:
        return 0.0
    d1 = (math.log(spot / strike) + 0.5 * (iv ** 2) * t_years) / (iv * math.sqrt(t_years))
    pdf_d1 = (1.0 / math.sqrt(2.0 * math.pi)) * math.exp(-0.5 * d1 * d1)
    return pdf_d1 / (spot * iv * math.sqrt(t_years))


@dataclass
class GammaProfile:
    spot: float
    expiries_used: List[str]
    max_gamma_strike: float
    call_wall: float
    put_wall: float
    gamma_flip: Optional[float]
    net_gex_m: float
    regime_label: str
    df_strikes: pd.DataFrame


@dataclass
class PatternRead:
    structure: str
    pattern: str
    vol_contraction: bool
    vol_ratio: float
    pivot_high: float
    pivot_low: float
    ema9: float
    ema21: float
    atr: float


# ---------------------------------------------------------------------------
# Data Fetchers
# ---------------------------------------------------------------------------
@st.cache_data(ttl=600, show_spinner=False)
def load_price_data(ticker: str, tf_label: str) -> pd.DataFrame:
    tk = ticker.strip().upper()
    if tf_label == "2H":
        raw = yf.download(tk, period="60d", interval="1h", auto_adjust=True, progress=False, threads=False)
    elif tf_label == "Daily":
        raw = yf.download(tk, period="1y", interval="1d", auto_adjust=True, progress=False, threads=False)
    else:
        raw = yf.download(tk, period="3y", interval="1wk", auto_adjust=True, progress=False, threads=False)

    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in raw.columns]
    df = raw[cols].dropna(how="all").copy()
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert(None)
    df.index = idx
    df = df[~df.index.duplicated(keep="last")].sort_index()

    if tf_label == "2H" and not df.empty:
        df = df.resample("2h").agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
        }).dropna(subset=["Close"])

    return df.dropna(subset=["Close"])


@st.cache_data(ttl=900, show_spinner=False)
def _compute_gamma_profile_raw(ticker: str, spot: float, max_expiries: int = 3) -> Optional[Dict[str, object]]:
    """
    Aggregates Open Interest & approximated Gamma Exposure (GEX) across the nearest
    liquid expirations. Convention: Dealer Net GEX = (Call GEX - Put GEX) per 1% move.
    """
    try:
        tk = yf.Ticker(ticker.strip().upper())
        expiries = list(tk.options or [])[:max_expiries]
        if not expiries:
            return None

        now = pd.Timestamp.now().normalize()
        rows: List[Dict[str, float]] = []

        for exp in expiries:
            exp_dt = pd.to_datetime(exp)
            dte = max((exp_dt - now).days, 1)
            t_years = dte / 365.0
            chain = tk.option_chain(exp)

            for side, df_side in (("call", chain.calls), ("put", chain.puts)):
                if df_side is None or df_side.empty:
                    continue
                for _, r in df_side.iterrows():
                    strike = float(r.get("strike", 0.0) or 0.0)
                    oi = float(r.get("openInterest", 0.0) or 0.0)
                    iv = float(r.get("impliedVolatility", 0.0) or 0.0)
                    if strike <= 0 or oi <= 0:
                        continue
                    # Focus within +/- 35% of spot for clean dealer wall resolution
                    if strike < spot * 0.65 or strike > spot * 1.35:
                        continue
                    gamma = _bs_gamma(spot, strike, t_years, iv if iv > 0.05 else 0.45)
                    # GEX ($ per 1% move)
                    gex = gamma * oi * 100.0 * (spot ** 2) * 0.01
                    signed_gex = gex if side == "call" else -gex
                    rows.append({
                        "strike": strike,
                        "call_oi": oi if side == "call" else 0.0,
                        "put_oi": oi if side == "put" else 0.0,
                        "call_gex": gex if side == "call" else 0.0,
                        "put_gex": gex if side == "put" else 0.0,
                        "net_gex": signed_gex,
                    })

        if not rows:
            return None

        agg = pd.DataFrame(rows).groupby("strike", as_index=False).sum().sort_values("strike")
        agg["abs_gex"] = agg["call_gex"] + agg["put_gex"]

        call_wall = float(agg.loc[agg["call_gex"].idxmax(), "strike"])
        put_wall = float(agg.loc[agg["put_gex"].idxmax(), "strike"])
        max_gamma_strike = float(agg.loc[agg["abs_gex"].idxmax(), "strike"])
        net_gex_m = float(agg["net_gex"].sum()) / 1e6

        # Approximate Gamma Flip: strike where cumulative net GEX crosses zero
        agg["cum_gex"] = agg["net_gex"].cumsum()
        flip = None
        signs = np.sign(agg["cum_gex"].to_numpy())
        crossings = np.where(np.diff(signs) != 0)[0]
        if len(crossings) > 0:
            flip = float(agg.iloc[crossings[-1]]["strike"])

        if net_gex_m > 5.0:
            regime = "Positive Gamma (Pin / Mean-Reverting)"
        elif net_gex_m < -5.0:
            regime = "Negative Gamma (Volatility Expansion)"
        else:
            regime = "Neutral Gamma (Transition / Pivot)"

        return {
            "spot": spot,
            "expiries_used": expiries,
            "max_gamma_strike": max_gamma_strike,
            "call_wall": call_wall,
            "put_wall": put_wall,
            "gamma_flip": flip,
            "net_gex_m": round(net_gex_m, 2),
            "regime_label": regime,
            "df_strikes": agg,
        }
    except Exception:
        return None


def compute_gamma_profile(ticker: str, spot: float, max_expiries: int = 3) -> Optional[GammaProfile]:
    raw = _compute_gamma_profile_raw(ticker, spot, max_expiries=max_expiries)
    if raw is None:
        return None
    return GammaProfile(**raw)


# ---------------------------------------------------------------------------
# Technical Structure & Chart Pattern Helper
# ---------------------------------------------------------------------------
def analyze_pattern(df: pd.DataFrame) -> PatternRead:
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    vol = df["Volume"].fillna(0.0).astype(float)

    ema9 = float(close.ewm(span=9, adjust=False).mean().iloc[-1])
    ema21 = float(close.ewm(span=21, adjust=False).mean().iloc[-1])
    prev_c = close.shift(1).fillna(close)
    tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    atr = float(tr.tail(14).mean()) if len(tr) >= 14 else float(tr.mean())

    win = df.tail(min(30, len(df)))
    pivot_high = float(win["High"].max())
    pivot_low = float(win["Low"].min())

    # Compare recent 10-bar volume to prior 20-bar baseline
    v_recent = float(vol.tail(10).mean())
    v_base = float(vol.tail(30).iloc[:-10].mean()) if len(vol) >= 20 else float(vol.mean())
    vol_ratio = (v_recent / v_base) if v_base > 0 else 1.0
    vol_contraction = vol_ratio < 0.85

    # Higher highs / higher lows check across 3 segments
    segs = np.array_split(win, 3)
    h1, h2, h3 = [float(s["High"].max()) for s in segs]
    l1, l2, l3 = [float(s["Low"].min()) for s in segs]

    if h3 >= h2 >= h1 * 0.99 and l3 >= l2 >= l1 * 0.99:
        structure = "Bullish (HH / HL)"
    elif h3 <= h2 <= h1 * 1.01 and l3 <= l2 <= l1 * 1.01:
        structure = "Bearish (LH / LL)"
    else:
        structure = "Range / Coiling"

    # Pattern heuristic
    if h3 < h2 and l3 > l2 and vol_contraction:
        pattern = "Pennant / Tight Coil (Vol Dry-Up)"
    elif structure.startswith("Bullish") and float(close.iloc[-1]) < pivot_high * 0.98 and vol_contraction:
        pattern = "Bull Flag Consolidation"
    elif structure.startswith("Bearish") and float(close.iloc[-1]) > pivot_low * 1.02 and vol_contraction:
        pattern = "Bear Flag / Weak Bounce"
    elif float(close.iloc[-1]) >= pivot_high * 0.99:
        pattern = "Breakout Attempt / Testing Supply"
    else:
        pattern = "Active Range Structure"

    return PatternRead(
        structure=structure,
        pattern=pattern,
        vol_contraction=vol_contraction,
        vol_ratio=round(vol_ratio, 2),
        pivot_high=round(pivot_high, 2),
        pivot_low=round(pivot_low, 2),
        ema9=round(ema9, 2),
        ema21=round(ema21, 2),
        atr=round(atr, 2),
    )


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def build_price_chart(df: pd.DataFrame, ticker: str, tf_label: str, gp: Optional[GammaProfile], pr: PatternRead) -> go.Figure:
    sub = df.tail(140).copy()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.76, 0.24], vertical_spacing=0.04)

    fig.add_trace(
        go.Candlestick(
            x=sub.index, open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"],
            name=tf_label, increasing_line_color="#10b981", decreasing_line_color="#ef4444",
        ),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=sub.index, y=sub["Close"].ewm(span=9, adjust=False).mean(), name="9 EMA", line=dict(color="#38bdf8", width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sub.index, y=sub["Close"].ewm(span=21, adjust=False).mean(), name="21 EMA", line=dict(color="#a78bfa", width=1.6)), row=1, col=1)

    if gp is not None:
        fig.add_hline(y=gp.call_wall, line_dash="dash", line_width=1.8, line_color="#ef4444", annotation_text=f"Call Wall / Res (${gp.call_wall:,.2f})", annotation_position="top left", row=1, col=1)
        fig.add_hline(y=gp.put_wall, line_dash="dash", line_width=1.8, line_color="#10b981", annotation_text=f"Put Wall / Sup (${gp.put_wall:,.2f})", annotation_position="bottom left", row=1, col=1)
        fig.add_hline(y=gp.max_gamma_strike, line_dash="dot", line_width=2.0, line_color="#f59e0b", annotation_text=f"Max Gamma (${gp.max_gamma_strike:,.2f})", annotation_position="top right", row=1, col=1)
        if gp.gamma_flip is not None:
            fig.add_hline(y=gp.gamma_flip, line_dash="dashdot", line_width=1.3, line_color="#94a3b8", annotation_text=f"Gamma Flip (${gp.gamma_flip:,.2f})", annotation_position="bottom right", row=1, col=1)

    bar_colors = ["#10b981" if c >= o else "#ef4444" for o, c in zip(sub["Open"], sub["Close"])]
    fig.add_trace(go.Bar(x=sub.index, y=sub["Volume"].fillna(0.0), name="Volume", marker_color=bar_colors), row=2, col=1)

    fig.update_layout(
        title=f"{ticker} — {tf_label} | {pr.pattern}",
        template="plotly_dark",
        paper_bgcolor="#0b0f17",
        plot_bgcolor="#0b0f17",
        height=540,
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.07, x=0),
    )
    return fig


def build_gamma_bar_chart(gp: GammaProfile, ticker: str) -> go.Figure:
    s = gp.df_strikes
    colors = ["#10b981" if v >= 0 else "#ef4444" for v in s["net_gex"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=s["strike"], y=s["net_gex"] / 1e6, marker_color=colors, name="Net GEX ($M)"))
    fig.add_vline(x=gp.spot, line_dash="dash", line_color="#38bdf8", annotation_text=f"Spot ${gp.spot:,.2f}")
    fig.update_layout(
        title=f"{ticker} — Dealer Net GEX by Strike ($M / 1% Move)",
        xaxis_title="Strike Price",
        yaxis_title="Net GEX ($M)",
        template="plotly_dark",
        paper_bgcolor="#0b0f17",
        plot_bgcolor="#0b0f17",
        height=300,
    )
    return fig


# ---------------------------------------------------------------------------
# Main Render Function (Standalone or Embedded inside main_app.py)
# ---------------------------------------------------------------------------
def render_han_dashboard() -> None:
    st.markdown(
        """
        <style>
        .han-box {
            background: #111827;
            border: 1px solid #1f2937;
            border-left: 4px solid #f59e0b;
            border-radius: 6px;
            padding: 14px 18px;
            margin-bottom: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    c_tk, c_tf, c_exp = st.columns([1.4, 1.0, 1.0])
    default_tk = str(st.session_state.get("active_ticker") or "NVDA").strip().upper() or "NVDA"
    if "han_ticker_input" not in st.session_state:
        st.session_state["han_ticker_input"] = default_tk

    def _sync_han() -> None:
        tk = str(st.session_state.get("han_ticker_input", "NVDA")).strip().upper() or "NVDA"
        st.session_state["han_ticker_input"] = tk
        st.session_state["active_ticker"] = tk
        st.session_state["portal_global_ticker"] = tk

    with c_tk:
        ticker = st.text_input("Ticker", key="han_ticker_input", on_change=_sync_han).strip().upper() or "NVDA"
    with c_tf:
        tf_label = st.selectbox("Timeframe", ["Daily", "2H", "Weekly"], index=0, key="han_tf")
    with c_exp:
        max_exp = st.slider("Options Expiries", min_value=1, max_value=5, value=3, key="han_exp")

    st.session_state["active_ticker"] = ticker

    df = load_price_data(ticker, tf_label)
    if df.empty or len(df) < 15:
        st.error(f"Insufficient price history for {ticker} ({tf_label}).")
        return

    spot = float(df["Close"].iloc[-1])
    gp = compute_gamma_profile(ticker, spot, max_expiries=max_exp)
    pr = analyze_pattern(df)

    # Derive Asymmetric Trade Levels (blending Gamma Walls + Technical Structure)
    support_ref = gp.put_wall if gp else pr.pivot_low
    resist_ref = gp.call_wall if gp else pr.pivot_high
    magnet_ref = gp.max_gamma_strike if gp else round(0.5 * (support_ref + resist_ref), 2)

    entry_low = round(min(pr.ema21, max(support_ref, spot - 0.6 * pr.atr)), 2)
    entry_high = round(max(entry_low + 0.01, min(spot * 1.01, pr.ema9 * 1.015)), 2)
    mid_entry = 0.5 * (entry_low + entry_high)
    stop_level = round(min(entry_low - 0.9 * pr.atr, support_ref * 0.985), 2)
    primary_target = round(max(resist_ref, magnet_ref, mid_entry + 1.8 * max(mid_entry - stop_level, pr.atr)), 2)
    secondary_target = round(primary_target + 1.5 * pr.atr, 2)
    risk = max(mid_entry - stop_level, spot * 0.01)
    rr_primary = round((primary_target - mid_entry) / risk, 2)

    st.title(f"Han Akamatsu Setup — {ticker} ({tf_label})")
    st.caption("High-signal technical structure + options-derived dealer positioning. Not financial advice.")

    # Top KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Spot", f"${spot:,.2f}")
    k2.metric("Max Gamma", f"${gp.max_gamma_strike:,.2f}" if gp else "N/A")
    k3.metric("Call Wall (Res)", f"${gp.call_wall:,.2f}" if gp else f"${pr.pivot_high:,.2f}")
    k4.metric("Put Wall (Sup)", f"${gp.put_wall:,.2f}" if gp else f"${pr.pivot_low:,.2f}")
    k5.metric("R:R (Primary)", f"{rr_primary:.2f}R")

    # Candlestick Chart
    st.plotly_chart(build_price_chart(df, ticker, tf_label, gp, pr), width="stretch", config={"displaylogo": False})

    # Asymmetric Setup Summary + Conditional Scenarios
    col_l, col_r = st.columns([1.15, 1.0])
    with col_l:
        st.markdown(
            f"""
            <div class="han-box">
                <h4 style="margin-top:0;color:#f59e0b;">Asymmetric Setup Summary</h4>
                <p style="margin:4px 0;"><b>Preferred Entry Zone:</b> ${entry_low:,.2f} – ${entry_high:,.2f}</p>
                <p style="margin:4px 0;"><b>Invalidation / Stop Level:</b> ${stop_level:,.2f}</p>
                <p style="margin:4px 0;"><b>Primary Target:</b> ${primary_target:,.2f} ({rr_primary:.2f}R)</p>
                <p style="margin:4px 0;"><b>Secondary Target:</b> ${secondary_target:,.2f}</p>
                <p style="margin:4px 0;"><b>Structure / Pattern:</b> {pr.structure} · {pr.pattern}</p>
                <p style="margin:4px 0;"><b>Volume Contraction:</b> {"YES" if pr.vol_contraction else "NO"} ({pr.vol_ratio:.2f}x baseline)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_r:
        st.subheader("Conditional Scenarios")
        st.markdown(
            f"""
            - **Bull Trigger:** If **${resist_ref:,.2f}** breaks & holds on expanding volume → target **${primary_target:,.2f} → ${secondary_target:,.2f}**.
            - **Reject / Fade:** If rejected at **${resist_ref:,.2f}** or loses **${entry_low:,.2f}** → mean-revert to **${support_ref:,.2f}**.
            - **Invalidation:** Clean close below **${stop_level:,.2f}** breaks the asymmetric long thesis; step aside.
            """
        )

    # Gamma & Dealer Positioning Analysis
    st.subheader("Gamma & Dealer Positioning Analysis")
    if gp is not None:
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Net GEX", f"${gp.net_gex_m:,.1f}M")
        g2.metric("Dealer Regime", gp.regime_label.split("(")[0].strip())
        g3.metric("Gamma Flip", f"${gp.gamma_flip:,.2f}" if gp.gamma_flip else "N/A")
        g4.metric("Expiries", ", ".join(gp.expiries_used))
        st.plotly_chart(build_gamma_bar_chart(gp, ticker), width="stretch", config={"displaylogo": False})
    else:
        st.info(f"Options chain data unavailable for {ticker} via yfinance right now — showing technical pivot levels.")


if __name__ == "__main__":
    st.set_page_config(page_title="Han Akamatsu — TA + Gamma", page_icon="⚡", layout="wide")
    render_han_dashboard()
