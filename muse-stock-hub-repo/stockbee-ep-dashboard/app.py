import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import sys as _sys, os as _os
_ROOT_DIR = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
if _ROOT_DIR not in _sys.path:
    _sys.path.insert(0, _ROOT_DIR)
from trade_signal import render_trade_decision as _render_trade_decision


# -----------------------------------------------------------------------------
# Page Config & Dark Theme Styling
# -----------------------------------------------------------------------------
try:
    st.set_page_config(
        page_title="Stockbee Momentum & EP Scanner",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
except Exception:
    pass

st.markdown(
    """
    <style>
        .stApp { background-color: #0e1117; color: #fafafa; }
        div[data-testid="stMetric"] {
            background-color: #161b22;
            border: 1px solid #30363d;
            padding: 12px 16px;
            border-radius: 8px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Formatting & Validation Helpers
# -----------------------------------------------------------------------------
def is_valid_num(val) -> bool:
    try:
        return val is not None and pd.notna(val) and np.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def fmt_price(val, fallback="N/A") -> str:
    return f"${float(val):,.2f}" if is_valid_num(val) else fallback


def fmt_pct(val, plus=True, fallback="N/A") -> str:
    if not is_valid_num(val):
        return fallback
    return f"{float(val):+.2f}%" if plus else f"{float(val):.2f}%"


def fmt_large_num(val, is_currency=False, fallback="N/A") -> str:
    if not is_valid_num(val):
        return fallback
    n = float(val)
    prefix = "$" if is_currency else ""
    if abs(n) >= 1e12:
        return f"{prefix}{n / 1e12:.2f}T"
    if abs(n) >= 1e9:
        return f"{prefix}{n / 1e9:.2f}B"
    if abs(n) >= 1e6:
        return f"{prefix}{n / 1e6:.2f}M"
    if abs(n) >= 1e3:
        return f"{prefix}{n / 1e3:.2f}K"
    return f"{prefix}{n:,.0f}"


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in out.columns for col in required):
        return pd.DataFrame()
    out = out.dropna(subset=["Close", "Open"])
    out["Volume"] = pd.to_numeric(out["Volume"], errors="coerce").fillna(0.0)
    if out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    return out


# -----------------------------------------------------------------------------
# Cached Data Loaders
# -----------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def fetch_ohlcv(symbol: str, period: str = "5y") -> pd.DataFrame:
    df = pd.DataFrame()
    try:
        df = normalize_ohlcv(yf.Ticker(symbol).history(period=period, auto_adjust=False))
    except Exception:
        df = pd.DataFrame()

    if df.empty:
        try:
            dl = yf.download(
                symbol,
                period=period,
                interval="1d",
                progress=False,
                auto_adjust=False,
                threads=False,
            )
            df = normalize_ohlcv(dl)
        except Exception:
            df = pd.DataFrame()
    return df


@st.cache_data(ttl=600, show_spinner=False)
def fetch_fundamentals_and_earnings(symbol: str):
    ticker = yf.Ticker(symbol)
    try:
        info = ticker.info or {}
    except Exception:
        info = {}

    next_earn = "N/A"
    last_earn = "N/A"

    try:
        cal = ticker.calendar
        if isinstance(cal, dict) and "Earnings Date" in cal:
            dates = cal["Earnings Date"]
            if isinstance(dates, list) and len(dates) > 0:
                next_earn = str(dates[0])
            elif dates is not None:
                next_earn = str(dates)
    except Exception:
        pass

    try:
        ed = ticker.earnings_dates
        if ed is not None and not ed.empty:
            now = pd.Timestamp.now().normalize()
            idx = ed.index.tz_localize(None) if ed.index.tz is not None else ed.index
            future = sorted([d for d in idx if d >= now])
            past = sorted([d for d in idx if d < now], reverse=True)
            if future:
                next_earn = future[0].strftime("%Y-%m-%d")
            if past:
                last_earn = past[0].strftime("%Y-%m-%d")
    except Exception:
        pass

    return info, next_earn, last_earn


# -----------------------------------------------------------------------------
# Core Stockbee Indicator & Signal Calculations
# -----------------------------------------------------------------------------
def compute_stockbee_metrics(
    df: pd.DataFrame,
    burst_threshold_pct: float,
    vol_surge_mult: float,
    ep_gap_pct: float = 5.0,
    ep_rvol_min: float = 2.0,
) -> pd.DataFrame:
    d = df.copy()
    d["Prev_Close"] = d["Close"].shift(1)
    d["Prev_Vol"] = d["Volume"].shift(1)
    d["Close_Pct_Chg"] = ((d["Close"] - d["Prev_Close"]) / d["Prev_Close"]) * 100.0
    d["Open_Close_Pct"] = ((d["Close"] - d["Open"]) / d["Open"]) * 100.0
    d["Gap_Pct"] = ((d["Open"] - d["Prev_Close"]) / d["Prev_Close"]) * 100.0

    d["EMA_10"] = d["Close"].ewm(span=10, adjust=False).mean()
    d["EMA_20"] = d["Close"].ewm(span=20, adjust=False).mean()
    d["SMA_50"] = d["Close"].rolling(50).mean()
    d["SMA_200"] = d["Close"].rolling(200).mean()

    d["Vol_SMA_50"] = d["Volume"].rolling(50).mean()
    d["RVOL"] = np.where(d["Vol_SMA_50"] > 0, d["Volume"] / d["Vol_SMA_50"], np.nan)

    d["Avg_7"] = d["Close"].rolling(7).mean()
    d["Avg_65"] = d["Close"].rolling(65).mean()
    d["Trend_Intensity"] = np.where(d["Avg_65"] > 0, d["Avg_7"] / d["Avg_65"], np.nan)

    vol_burst_ok = (d["RVOL"] >= vol_surge_mult) | (d["Volume"] > d["Prev_Vol"])
    d["Burst_Bull"] = (d["Close_Pct_Chg"] >= burst_threshold_pct) & vol_burst_ok
    d["Burst_Bear"] = (d["Close_Pct_Chg"] <= -burst_threshold_pct) & vol_burst_ok

    d["EP_Bull"] = (d["Gap_Pct"] >= ep_gap_pct) & (d["RVOL"] >= ep_rvol_min)
    d["EP_Bear"] = (d["Gap_Pct"] <= -ep_gap_pct) & (d["RVOL"] >= ep_rvol_min)
    return d


def period_return(df: pd.DataFrame, trading_days: int):
    if df is None or len(df) <= trading_days:
        return None
    end_c = df["Close"].iloc[-1]
    start_c = df["Close"].iloc[-(trading_days + 1)]
    if is_valid_num(end_c) and is_valid_num(start_c) and float(start_c) != 0:
        return ((float(end_c) - float(start_c)) / float(start_c)) * 100.0
    return None


# -----------------------------------------------------------------------------
# Sidebar Inputs
# -----------------------------------------------------------------------------
st.sidebar.title("⚡ Stockbee EP & Momentum")
_active_tk = str(st.session_state.get("active_ticker") or "NVDA").strip().upper() or "NVDA"
if st.session_state.get("ep_ticker_input") != _active_tk and st.session_state.get("_last_synced_ticker") == _active_tk:
    st.session_state["ep_ticker_input"] = _active_tk
elif "ep_ticker_input" not in st.session_state:
    st.session_state["ep_ticker_input"] = _active_tk
def _sync_ep_ticker_input() -> None:
    _v = str(st.session_state.get("ep_ticker_input", "NVDA")).upper().strip() or "NVDA"
    st.session_state["ep_ticker_input"] = _v
    st.session_state["active_ticker"] = _v
    st.session_state["portal_global_ticker"] = _v
    st.session_state["_last_synced_ticker"] = _v
ticker_input = st.sidebar.text_input("Stock Ticker", key="ep_ticker_input", on_change=_sync_ep_ticker_input).upper().strip()
timeframe = st.sidebar.selectbox("Chart Timeframe", options=["6mo", "1y", "2y", "5y"], index=1)

st.sidebar.subheader("Signal Thresholds")
burst_thresh = st.sidebar.slider("Momentum Burst Threshold (%)", 2.0, 15.0, 4.0, 0.5)
vol_mult = st.sidebar.slider("Volume Surge Multiplier (x 50d Avg)", 1.0, 4.0, 1.5, 0.1)

st.sidebar.subheader("Moving Average Overlays")
show_ema10 = st.sidebar.checkbox("10 EMA", value=True)
show_ema20 = st.sidebar.checkbox("20 EMA", value=True)
show_sma50 = st.sidebar.checkbox("50 SMA", value=True)
show_sma200 = st.sidebar.checkbox("200 SMA", value=True)

if st.sidebar.button("🔄 Refresh Data"):
    fetch_ohlcv.clear()
    fetch_fundamentals_and_earnings.clear()
    st.rerun()

if not ticker_input:
    st.info("Enter a stock ticker symbol in the sidebar to begin.")
    st.stop()

with st.spinner(f"Loading market data for {ticker_input}..."):
    full_df = fetch_ohlcv(ticker_input, period="5y")
    spy_df = fetch_ohlcv("SPY", period="1y")
    qqq_df = fetch_ohlcv("QQQ", period="1y")
    info, next_earn, last_earn = fetch_fundamentals_and_earnings(ticker_input)

if full_df.empty or len(full_df) < 10:
    st.error(f"Could not retrieve sufficient market data for **{ticker_input}**. Check the ticker symbol and try again.")
    st.stop()

calc_full = compute_stockbee_metrics(full_df, burst_thresh, vol_mult)
tf_days_map = {"6mo": 126, "1y": 252, "2y": 504, "5y": len(calc_full)}
chart_df = calc_full.tail(tf_days_map[timeframe]).copy()

latest = calc_full.iloc[-1]
latest_date = calc_full.index[-1].strftime("%Y-%m-%d")
curr_price = latest["Close"]
daily_chg = latest["Close_Pct_Chg"]
rvol_now = latest["RVOL"]
ti_score = latest["Trend_Intensity"]

high_52w = calc_full["High"].tail(252).max()
dist_52w = ((curr_price - high_52w) / high_52w) * 100.0 if is_valid_num(high_52w) and high_52w > 0 else None

ema10_val, ema20_val, sma50_val, sma200_val = latest["EMA_10"], latest["EMA_20"], latest["SMA_50"], latest["SMA_200"]
is_stacked = (
    is_valid_num(ema10_val) and is_valid_num(ema20_val)
    and is_valid_num(sma50_val) and is_valid_num(sma200_val)
    and (curr_price > ema10_val > ema20_val > sma50_val > sma200_val)
)

if is_valid_num(ti_score) and ti_score >= 1.05:
    ti_status = "Bullish"
elif is_valid_num(ti_score) and ti_score <= 0.95:
    ti_status = "Bearish"
else:
    ti_status = "Neutral"

company_name = info.get("shortName") or info.get("longName") or ticker_input
st.title(f"{ticker_input} — {company_name}")
st.caption(f"Data as of **{latest_date}**  |  Stacked Uptrend (Price > 10 > 20 > 50 > 200): **{'YES ✅' if is_stacked else 'NO ⚠️'}**")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Current Price", fmt_price(curr_price), fmt_pct(daily_chg, plus=True))
k2.metric("Relative Volume (RVOL)", f"{float(rvol_now):.2f}x" if is_valid_num(rvol_now) else "N/A", "vs 50d Avg")
k3.metric("Dist. from 52w High", fmt_pct(dist_52w, plus=True), f"High: {fmt_price(high_52w)}")
k4.metric("Trend Intensity (7/65)", f"{float(ti_score):.3f}" if is_valid_num(ti_score) else "N/A", ti_status)
earnings_display = next_earn if next_earn != "N/A" else last_earn
earnings_label = "Next Earnings Date" if next_earn != "N/A" else "Last Earnings Date"
k5.metric(earnings_label, earnings_display)

st.markdown("---")

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.74, 0.26])
fig.add_trace(
    go.Candlestick(
        x=chart_df.index, open=chart_df["Open"], high=chart_df["High"],
        low=chart_df["Low"], close=chart_df["Close"], name="OHLC",
        increasing_line_color="#10b981", decreasing_line_color="#ef4444",
    ),
    row=1, col=1,
)

for enabled, col, label, color, width in [
    (show_ema10, "EMA_10", "10 EMA", "#38bdf8", 1.3),
    (show_ema20, "EMA_20", "20 EMA", "#a78bfa", 1.3),
    (show_sma50, "SMA_50", "50 SMA", "#f59e0b", 1.8),
    (show_sma200, "SMA_200", "200 SMA", "#ec4899", 2.0),
]:
    if enabled and col in chart_df.columns:
        fig.add_trace(
            go.Scatter(x=chart_df.index, y=chart_df[col], mode="lines", name=label, line=dict(color=color, width=width)),
            row=1, col=1,
        )

ep_bull = chart_df[chart_df["EP_Bull"]]
ep_bear = chart_df[chart_df["EP_Bear"]]
burst_bull = chart_df[chart_df["Burst_Bull"] & ~chart_df["EP_Bull"]]
burst_bear = chart_df[chart_df["Burst_Bear"] & ~chart_df["EP_Bear"]]

if not burst_bull.empty:
    fig.add_trace(
        go.Scatter(
            x=burst_bull.index, y=burst_bull["Low"] * 0.975, mode="markers", name="Bull Momentum Burst",
            marker=dict(symbol="triangle-up", size=10, color="#22c55e"),
            text=[f"+{c:.1f}% | RVOL {r:.1f}x" for c, r in zip(burst_bull["Close_Pct_Chg"], burst_bull["RVOL"])],
            hovertemplate="%{x|%Y-%m-%d}<br>Bull Burst: %{text}<extra></extra>",
        ),
        row=1, col=1,
    )

if not burst_bear.empty:
    fig.add_trace(
        go.Scatter(
            x=burst_bear.index, y=burst_bear["High"] * 1.025, mode="markers", name="Bear Momentum Burst",
            marker=dict(symbol="triangle-down", size=10, color="#f87171"),
            text=[f"{c:.1f}% | RVOL {r:.1f}x" for c, r in zip(burst_bear["Close_Pct_Chg"], burst_bear["RVOL"])],
            hovertemplate="%{x|%Y-%m-%d}<br>Bear Burst: %{text}<extra></extra>",
        ),
        row=1, col=1,
    )

if not ep_bull.empty:
    fig.add_trace(
        go.Scatter(
            x=ep_bull.index, y=ep_bull["Low"] * 0.955, mode="markers+text", name="Bull EP Gap",
            text=["EP"] * len(ep_bull), textposition="bottom center", textfont=dict(color="#facc15", size=9),
            marker=dict(symbol="star", size=13, color="#facc15", line=dict(color="#000000", width=0.5)),
            hovertext=[f"Gap +{g:.1f}% | RVOL {r:.1f}x" for g, r in zip(ep_bull["Gap_Pct"], ep_bull["RVOL"])],
            hovertemplate="%{x|%Y-%m-%d}<br>Bull EP: %{hovertext}<extra></extra>",
        ),
        row=1, col=1,
    )

if not ep_bear.empty:
    fig.add_trace(
        go.Scatter(
            x=ep_bear.index, y=ep_bear["High"] * 1.045, mode="markers+text", name="Bear EP Gap",
            text=["EP"] * len(ep_bear), textposition="top center", textfont=dict(color="#fb923c", size=9),
            marker=dict(symbol="star", size=13, color="#fb923c", line=dict(color="#000000", width=0.5)),
            hovertext=[f"Gap {g:.1f}% | RVOL {r:.1f}x" for g, r in zip(ep_bear["Gap_Pct"], ep_bear["RVOL"])],
            hovertemplate="%{x|%Y-%m-%d}<br>Bear EP: %{hovertext}<extra></extra>",
        ),
        row=1, col=1,
    )

vol_colors = np.where(chart_df["Close"] >= chart_df["Open"], "#10b981", "#ef4444")
fig.add_trace(go.Bar(x=chart_df.index, y=chart_df["Volume"], name="Volume", marker_color=vol_colors, opacity=0.65), row=2, col=1)
fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df["Vol_SMA_50"], mode="lines", name="50d Avg Vol", line=dict(color="#facc15", width=1.6)), row=2, col=1)

fig.update_layout(
    template="plotly_dark", height=680, margin=dict(l=10, r=10, t=30, b=10),
    xaxis_rangeslider_visible=False,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
)
fig.update_yaxes(title_text="Price ($)", row=1, col=1, gridcolor="#21262d")
fig.update_yaxes(title_text="Volume", row=2, col=1, gridcolor="#21262d")
fig.update_xaxes(gridcolor="#21262d")

st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

col_left, col_right = st.columns([1, 1])
with col_left:
    st.subheader("Situational Awareness vs. Market")
    stk_1m, stk_3m = period_return(calc_full, 21), period_return(calc_full, 63)
    spy_1m, spy_3m = period_return(spy_df, 21), period_return(spy_df, 63)
    qqq_1m, qqq_3m = period_return(qqq_df, 21), period_return(qqq_df, 63)
    st.dataframe(
        pd.DataFrame([
            {"Symbol": ticker_input, "1M Return": fmt_pct(stk_1m), "3M Return": fmt_pct(stk_3m)},
            {"Symbol": "SPY", "1M Return": fmt_pct(spy_1m), "3M Return": fmt_pct(spy_3m)},
            {"Symbol": "QQQ", "1M Return": fmt_pct(qqq_1m), "3M Return": fmt_pct(qqq_3m)},
        ]),
        width="stretch", hide_index=True,
    )

with col_right:
    st.subheader("Key Fundamental Snapshot")
    short_pct = info.get("shortPercentOfFloat")
    short_display = f"{float(short_pct) * 100:.2f}%" if is_valid_num(short_pct) else "N/A"
    st.dataframe(
        pd.DataFrame([
            {"Metric": "Market Cap", "Value": fmt_large_num(info.get("marketCap"), is_currency=True)},
            {"Metric": "Float Shares", "Value": fmt_large_num(info.get("floatShares"))},
            {"Metric": "Shares Outstanding", "Value": fmt_large_num(info.get("sharesOutstanding"))},
            {"Metric": "Short % of Float", "Value": short_display},
            {"Metric": "Sector / Industry", "Value": f"{info.get('sector', 'N/A')} / {info.get('industry', 'N/A')}"},
        ]),
        width="stretch", hide_index=True,
    )

st.markdown("---")
st.subheader("Recent Momentum Burst & Episodic Pivot (EP) Events")

events_mask = calc_full["EP_Bull"] | calc_full["EP_Bear"] | calc_full["Burst_Bull"] | calc_full["Burst_Bear"]
events_df = calc_full[events_mask].copy()

if events_df.empty:
    st.info(f"No Momentum Burst or EP events detected for {ticker_input} at {burst_thresh:.1f}% / {vol_mult:.1f}x thresholds.")
else:
    def classify_event(row):
        if row["EP_Bull"]:
            return "Bull EP Gap"
        if row["EP_Bear"]:
            return "Bear EP Gap"
        if row["Burst_Bull"]:
            return "Bull Momentum Burst"
        return "Bear Momentum Burst"

    events_df["Event Type"] = events_df.apply(classify_event, axis=1)
    events_df = events_df.sort_index(ascending=False).head(15)

    display_events = pd.DataFrame({
        "Date": events_df.index.strftime("%Y-%m-%d"),
        "Event Type": events_df["Event Type"].values,
        "% Change": events_df["Close_Pct_Chg"].round(2).values,
        "Gap %": events_df["Gap_Pct"].round(2).values,
        "Volume": events_df["Volume"].astype(np.int64).values,
        "RVOL": events_df["RVOL"].round(2).values,
        "Close Price": events_df["Close"].round(2).values,
    })

    st.dataframe(
        display_events,
        width="stretch",
        hide_index=True,
        column_config={
            "% Change": st.column_config.NumberColumn(format="%.2f%%"),
            "Gap %": st.column_config.NumberColumn(format="%.2f%%"),
            "Volume": st.column_config.NumberColumn(format="%d"),
            "RVOL": st.column_config.NumberColumn(format="%.2fx"),
            "Close Price": st.column_config.NumberColumn(format="$%.2f"),
        },
    )
# --- Standardized TRADE / NO TRADE Card ---
if "latest" in locals() and "curr_price" in locals():
    _ep_burst = bool(latest.get("EP_Bull", False) or latest.get("Burst_Bull", False))
    _entry_px = float(curr_price)
    _low_raw = latest.get("Low", _entry_px * 0.94)
    _low_px = float(_low_raw) if (_low_raw == _low_raw) else _entry_px * 0.94
    _stop_px = max(_low_px, _entry_px * 0.93)
    _risk_px = max(_entry_px - _stop_px, _entry_px * 0.01)
    _target_px = _entry_px + (2.5 * _risk_px)
    _ti_ok = bool(locals().get("ti_score") == locals().get("ti_score") and float(locals().get("ti_score", 0.0)) >= 1.0)
    _render_trade_decision(
        symbol=ticker_input,
        strategy_name="Stockbee EP / Momentum",
        entry_price=_entry_px,
        stop_loss=_stop_px,
        target_price=_target_px,
        setup_passed=(_ep_burst and _ti_ok),
        reason=(
            f"Bullish {'EP Gap' if latest.get('EP_Bull', False) else 'Momentum Burst'} with Trend Intensity >= 1.0."
            if (_ep_burst and _ti_ok)
            else "Requires bullish EP Gap or Momentum Burst with Trend Intensity >= 1.0."
        ),
        min_rr=2.0,
    )

# --- Shared RS & Regime Hook ---
try:
    import sys as _sys
    from pathlib import Path as _Path
    _root = str(_Path(__file__).resolve().parent.parent)
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    from shared_rs_regime import render_rs_regime_strip as _rs_strip
except Exception:
    _rs_strip = None
