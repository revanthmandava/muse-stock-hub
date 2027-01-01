from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None

RATIO_CATALOG: List[Dict[str, str]] = [
    {"ratio": "RSP/SPY", "step": "Step 1", "role": "S&P 500 breadth", "up": "Equal wt leads", "down": "Cap wt leads"},
    {"ratio": "QQQE/QQQ", "step": "Step 1", "role": "NDX breadth", "up": "Equal wt leads", "down": "Cap wt leads"},
    {"ratio": "QQQ/SPY", "step": "Step 1", "role": "Index leadership", "up": "NDX leads", "down": "SPY leads"},
    {"ratio": "IWM/SPY", "step": "Step 1", "role": "Size", "up": "Small caps lead", "down": "Large caps lead"},
    {"ratio": "SMH/QQQ", "step": "Step 2", "role": "Semis", "up": "Chips lead", "down": "Chips lag"},
    {"ratio": "IGV/QQQ", "step": "Step 2", "role": "Software", "up": "SW leads", "down": "SW lags"},
    {"ratio": "XLF/SPY", "step": "Step 2", "role": "Financials", "up": "XLF leads", "down": "XLF lags"},
    {"ratio": "XLY/XLP", "step": "Step 2", "role": "Defensive", "up": "XLY leads", "down": "Staples lead"},
]

UNIVERSE_TICKERS: List[str] = [
    "SHOP", "NVDA", "TSLA", "AMD", "PLTR", "COST", "META", "AVGO",
    "MSFT", "AMZN", "GOOGL", "SPY", "QQQ", "IWM", "SMH", "IGV",
    "XLF", "XLY", "XLP", "RSP", "QQQE",
]

TRADE_PRESETS: Dict[str, Dict[str, object]] = {
    "SHOP": {"setup": "Stockbee EP / Momentum", "benchmark": "IGV", "entry": 165.71, "stop": 161.00, "target": 177.49, "ti": 0.72, "ep_vol": False},
    "AMD": {"setup": "RS Breakout / VCP", "benchmark": "SMH", "entry": 142.50, "stop": 135.40, "target": 163.80, "ti": 1.18, "ep_vol": True},
    "PLTR": {"setup": "Step 3 RS / Burst", "benchmark": "IGV", "entry": 78.20, "stop": 73.90, "target": 91.10, "ti": 1.06, "ep_vol": True},
    "COST": {"setup": "Defensive Leader", "benchmark": "XLP", "entry": 912.00, "stop": 884.00, "target": 996.00, "ti": 0.94, "ep_vol": False},
    "NVDA": {"setup": "AI Leader / RS Setup", "benchmark": "SMH", "entry": 135.00, "stop": 128.25, "target": 155.25, "ti": 1.15, "ep_vol": True},
}


def usd_metric(val: float) -> str:
    return f"${val:,.2f}"


def usd_md(val: float) -> str:
    return f"\\${val:,.2f}"


def _synth_series(seed: int, days: int = 130, base: float = 100.0, drift: float = 0.0005) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    close = base * np.cumprod(1.0 + rng.normal(drift, 0.011, size=days))
    vol = rng.integers(15_000_000, 42_000_000, size=days).astype(float)
    return pd.DataFrame({"Close": close, "Volume": vol}, index=idx)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_ratio(num: str, den: str, period: str, allow_live: bool) -> Tuple[pd.DataFrame, str]:
    seed = abs(hash(f"{num}:{den}:{period}")) % 100_000
    if allow_live and yf is not None:
        try:
            df = yf.download([num, den], period=period, interval="1d", auto_adjust=True, progress=False, threads=False)
            if not df.empty and "Close" in df:
                c = df["Close"].dropna(how="all")
                if num in c.columns and den in c.columns:
                    ratio = (c[num] / c[den]).dropna()
                    vol = df["Volume"][num].reindex(ratio.index).fillna(0.0) if "Volume" in df and num in df["Volume"].columns else pd.Series(1.0, index=ratio.index)
                    out = pd.DataFrame({"Ratio": ratio, "Volume": vol}).dropna()
                    if len(out) >= 25:
                        return out, "LIVE"
        except Exception:
            pass
    drift = -0.0006 if (num == "XLY" and den == "XLP") else 0.0006
    a = _synth_series(seed + 1, drift=drift)
    b = _synth_series(seed + 2, drift=0.0004)
    return pd.DataFrame({"Ratio": a["Close"] / b["Close"], "Volume": a["Volume"]}), "SIM"



def exact_rs_change(num_close: pd.Series, den_close: pd.Series, lookback: int = 20) -> float:
    if len(num_close) <= lookback or len(den_close) <= lookback:
        return 0.0
    r_num = num_close.iloc[-1] / num_close.iloc[-1 - lookback] - 1.0
    r_den = den_close.iloc[-1] / den_close.iloc[-1 - lookback] - 1.0
    denom = 1.0 + r_den
    if denom == 0:
        return 0.0
    return float(((1.0 + r_num) / denom - 1.0) * 100.0)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_last_closes(tickers: Tuple[str, ...], allow_live: bool) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not allow_live or yf is None:
        return out
    try:
        df = yf.download(list(tickers), period="10d", interval="1d", auto_adjust=True, progress=False, threads=False)
        if not df.empty and "Close" in df:
            c = df["Close"].dropna(how="all")
            for t in tickers:
                if t in c.columns:
                    s = c[t].dropna()
                    if not s.empty:
                        out[t] = float(s.iloc[-1])
    except Exception:
        pass
    return out


@st.cache_data(ttl=300, show_spinner=False)
def load_history_tickers() -> List[str]:
    candidates = [
        Path(__file__).resolve().parent.parent / "stock_search_history.xlsx",
        Path.cwd() / "stock_search_history.xlsx",
    ]
    for path in candidates:
        if path.exists():
            try:
                xl = pd.ExcelFile(path)
                for sheet in xl.sheet_names:
                    df = xl.parse(sheet)
                    for col in df.columns:
                        if str(col).strip().lower() in {"ticker", "symbol", "tickers", "symbols"}:
                            vals = [str(x).strip().upper() for x in df[col].dropna().tolist()]
                            cleaned = [v for v in vals if v.isalpha() and 1 <= len(v) <= 6]
                            if cleaned:
                                return list(dict.fromkeys(cleaned))
            except Exception:
                pass
    return []

def render_rs_command_center(embedded: bool = False) -> None:
    if not embedded:
        try:
            st.set_page_config(page_title="RS & Regime Command Center", page_icon="📡", layout="wide")
        except Exception:
            pass

    st.markdown(
        """
        <style>
        .block-container{padding-top:1rem;padding-bottom:2rem;max-width:1460px;}
        .hdr{background:#0b1220;border:1px solid #1e293b;border-radius:10px;padding:14px 20px;display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:12px;overflow:visible;}
        .hdr-t{font-size:20px;font-weight:700;color:#f8fafc;line-height:1.25;}
        .hdr-s{font-size:12px;color:#94a3b8;font-family:ui-monospace,monospace;}
        .banner{background:#09111f;border:1px solid #1d3557;border-left:3px solid #38bdf8;border-radius:8px;padding:10px 14px;font-size:13px;color:#cbd5e1;margin-bottom:12px;}
        .alert-rot{background:#2a1215;border:1px solid #7f1d1d;color:#fecaca;border-radius:8px;padding:9px 14px;font-size:13px;margin-bottom:12px;}
        .grid-8{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin-bottom:14px;}
        .rcard{background:#0c1322;border:1px solid #1e293b;border-radius:8px;padding:11px 13px;}
        .rcard-top{display:flex;justify-content:space-between;font-weight:700;color:#f8fafc;font-size:14px;}
        .rcard-role{font-size:11px;color:#64748b;margin-top:2px;}
        .rcard-chg{font-family:ui-monospace,monospace;font-size:15px;margin-top:6px;}
        .pos{color:#34d399;}.neg{color:#f87171;}
        .exec{background:#0b1220;border:1px solid #1e293b;border-radius:10px;padding:16px;}
        .pill-no{background:#450a0a;color:#fca5a5;border:1px solid #991b1b;padding:3px 9px;border-radius:999px;font-size:11px;font-weight:700;}
        .pill-go{background:#052e16;color:#86efac;border:1px solid #166534;padding:3px 9px;border-radius:999px;font-size:11px;font-weight:700;}
        .mono{font-family:ui-monospace,monospace;font-variant-numeric:tabular-nums;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### Controls")
        allow_live = st.toggle("Live yfinance (per-pair fallback)", value=True)
        period = st.selectbox("Lookback", ["3mo", "6mo", "1y"], index=1)
        step_filter = st.multiselect("Steps", ["Step 1", "Step 2"], default=["Step 1", "Step 2"])
        show_div = st.checkbox("Drawdown Divergence", value=True)
        sim_override = st.checkbox("Simulation Override", value=False)
        acct = st.number_input("Account ($)", min_value=5000.0, value=100000.0, step=5000.0)
        risk_pct = st.slider("Risk / Trade (%)", 0.25, 2.5, 1.25, 0.25)

    cards_html = []
    modes = set()
    xly_chg = 0.0
    for item in RATIO_CATALOG:
        if item["step"] not in step_filter:
            continue
        num, den = item["ratio"].split("/")
        df, mode = fetch_ratio(num, den, period, allow_live)
        modes.add(mode)
        chg = (df["Ratio"].iloc[-1] / df["Ratio"].iloc[-21] - 1.0) * 100.0 if len(df) >= 21 else 0.0
        if item["ratio"] == "XLY/XLP":
            xly_chg = chg
        cls = "pos" if chg >= 0 else "neg"
        sig = item["up"] if chg >= 0 else item["down"]
        cards_html.append(
            f'<div class="rcard"><div class="rcard-top"><span>{item["ratio"]}</span><span class="mono {cls}">{chg:+.2f}%</span></div>'
            f'<div class="rcard-role">{item["step"]} · {item["role"]}</div>'
            f'<div class="rcard-chg {cls}">{sig}</div></div>'
        )

    mode_badge = " / ".join(sorted(modes)) if modes else "SIM"
    st.markdown(
        f'<div class="hdr"><div class="hdr-t">Relative Strength & Regime Command Center</div>'
        f'<div class="hdr-s">DATA: {mode_badge} · WIN: {period}</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="banner"><strong>Ratio Formula:</strong> <span class="mono">(1 + Stock Return) / (1 + Benchmark Return) - 1</span> '
        '· Example: <span class="mono">-3%</span> vs <span class="mono">-10%</span> = <span class="mono">+7.8%</span> RS · Volume confirms after RS.</div>',
        unsafe_allow_html=True,
    )

    if xly_chg < 0:
        st.markdown(
            f'<div class="alert-rot"><strong>Defensive Rotation Alert:</strong> XLY/XLP is <span class="mono">{xly_chg:+.2f}%</span> — staples (COST, WMT) leading over discretionary.</div>',
            unsafe_allow_html=True,
        )

    st.markdown(f'<div class="grid-8">{"".join(cards_html)}</div>', unsafe_allow_html=True)

    pair_choices = [r["ratio"] for r in RATIO_CATALOG] + ["SHOP/IGV", "AMD/SMH", "PLTR/IGV", "CUSTOM"]
    c_sel, c_num, c_den = st.columns([2, 1, 1])
    pick = c_sel.selectbox("Chart Ratio / Pair", pair_choices, index=0)
    if pick == "CUSTOM":
        num_t = c_num.text_input("Num", "SHOP").upper().strip() or "SHOP"
        den_t = c_den.text_input("Den", "IGV").upper().strip() or "IGV"
    else:
        num_t, den_t = pick.split("/")

    pdf, pmode = fetch_ratio(num_t, den_t, period, allow_live)
    rvol = pdf["Volume"] / pdf["Volume"].rolling(20).mean().replace(0, np.nan)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.05)
    fig.add_trace(go.Scatter(x=pdf.index, y=pdf["Ratio"], name=f"{num_t}/{den_t}", line=dict(color="#38bdf8", width=2.2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=pdf.index, y=pdf["Ratio"].rolling(20).mean(), name="20d SMA", line=dict(color="#f59e0b", dash="dot")), row=1, col=1)
    if show_div:
        fig.add_trace(go.Scatter(x=pdf.index, y=pdf["Ratio"].rolling(15).min(), name="Divergence Floor", line=dict(color="#a78bfa", width=1.2)), row=1, col=1)
    fig.add_trace(go.Bar(x=pdf.index, y=rvol.fillna(1.0), name="RVOL", marker_color="#475569"), row=2, col=1)
    fig.update_layout(paper_bgcolor="#060a12", plot_bgcolor="#0c1322", font=dict(color="#cbd5e1"), height=410, margin=dict(l=12, r=12, t=20, b=12))
    fig.update_xaxes(gridcolor="#1e293b")
    fig.update_yaxes(gridcolor="#1e293b")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

    hist_tickers = load_history_tickers()
    if st.sidebar.button("🔄 Refresh RS Data", key="rs_force_refresh"):
        st.cache_data.clear()
        st.rerun()
    _active_tk = str(st.session_state.get("active_ticker") or "").strip().upper()
    if _active_tk and _active_tk not in st.session_state.get("custom_ticker_pool", []):
        st.session_state["custom_ticker_pool"] = [_active_tk] + list(st.session_state.get("custom_ticker_pool", []))
    custom_pool: List[str] = st.session_state.setdefault("custom_ticker_pool", ["CSCO"])

    add_col, btn_col, src_col = st.columns([1.6, 0.8, 1.6])
    new_sym = add_col.text_input("Add / Lookup Any Ticker", value="", placeholder="e.g. CSCO, ORCL, CRM", key="lookup_sym_input").strip().upper()
    if btn_col.button("Load Ticker", key="load_sym_btn") and new_sym:
        if new_sym not in custom_pool:
            custom_pool.insert(0, new_sym)
        st.session_state["setup_option_select"] = new_sym
    src_mode = src_col.selectbox("Option Source", ["All (Universe + History + Added)", "History File", "Core Universe"], index=0)

    if src_mode == "History File" and hist_tickers:
        base_opts = hist_tickers
    elif src_mode == "Core Universe":
        base_opts = list(dict.fromkeys(list(TRADE_PRESETS.keys()) + UNIVERSE_TICKERS))
    else:
        base_opts = list(dict.fromkeys(custom_pool + list(TRADE_PRESETS.keys()) + UNIVERSE_TICKERS + hist_tickers))

    t_col, c_col, g1, g2 = st.columns([1.4, 1.1, 1.2, 1.3])
    picked_opt = t_col.selectbox("Select Ticker Option", base_opts, index=0, key="setup_option_select")
    ticker = picked_opt
    c_col.caption(f"Active: {ticker} ({len(base_opts)} options)")
    preset = TRADE_PRESETS.get(ticker, {"setup": "Live Option Setup", "benchmark": "SPY", "entry": 100.0, "stop": 95.0, "target": 115.0, "ti": 1.0, "ep_vol": False})
    ti = g1.slider("Trend Intensity", 0.2, 2.5, float(preset["ti"]), 0.05)
    ep_ok = g2.checkbox("EP / Volume Confirmed", value=bool(preset["ep_vol"]))

    fetch_set = tuple(dict.fromkeys(list(TRADE_PRESETS.keys()) + [ticker]))
    live_closes = fetch_last_closes(fetch_set, allow_live)
    use_live_px = st.checkbox("Anchor Entry/Stop/Target to live close (3.0R)", value=True)
    if use_live_px and ticker in live_closes:
        entry = round(live_closes[ticker], 2)
        stop = round(entry * 0.95, 2)
        risk_tmp = max(entry - stop, 0.01)
        target = round(entry + 3.0 * risk_tmp, 2)
        px_src = "LIVE CLOSE"
    else:
        entry, stop, target = float(preset["entry"]), float(preset["stop"]), float(preset["target"])
        px_src = "STATIC PRESET"
    rps = max(entry - stop, 0.01)
    rr = (target - entry) / rps
    unlocked = (ti >= 1.0 and ep_ok) or sim_override
    pill = '<span class="pill-go">TRADE</span>' if unlocked else '<span class="pill-no">NO TRADE</span>'
    shares = int(math.floor((acct * risk_pct / 100.0) / rps))

    blockers = []
    if ti < 1.0:
        blockers.append(f"TI {ti:.2f} < 1.00")
    if not ep_ok:
        blockers.append("EP/Vol OFF")
    if xly_chg < 0:
        blockers.append("XLY/XLP falling")
    gate_msg = "Unlocked" if unlocked else "Blocked by: " + " | ".join(blockers)

    st.markdown(
        f'<div class="exec">{pill} <strong style="font-size:17px;margin-left:8px;">{ticker} — {preset["setup"]}</strong>'
        f'<div style="color:#94a3b8;font-size:13px;margin-top:6px;">R:R <span class="mono">{rr:.2f}R</span> · {gate_msg} · Pair Mode: <span class="mono">{pmode}</span> · Price: <span class="mono">{px_src}</span></div></div>',
        unsafe_allow_html=True,
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Entry", usd_metric(entry))
    m2.metric("Stop-Loss", usd_metric(stop), f"{((stop - entry) / entry) * 100:.1f}%")
    m3.metric("Target", usd_metric(target), f"{((target - entry) / entry) * 100:+.1f}%")
    m4.metric("Size", f"{shares:,} shs", f"Risk {usd_metric(shares * rps)}")

    st.caption("Rule-based illustrative output only; not financial advice.")


if __name__ == "__main__":
    render_rs_command_center(embedded=False)
