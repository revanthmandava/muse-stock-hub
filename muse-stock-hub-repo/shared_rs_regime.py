from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import streamlit as st

try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None

CORE_UNIVERSE: List[str] = [
    "SHOP", "NVDA", "TSLA", "AMD", "PLTR", "COST", "META", "AVGO", "CSCO",
    "MSFT", "AMZN", "GOOGL", "SPY", "QQQ", "IWM", "SMH", "IGV", "XLF", "XLY", "XLP", "RSP", "QQQE",
]


@st.cache_data(ttl=300, show_spinner=False)
def load_history_tickers() -> List[str]:
    root = Path(__file__).resolve().parent
    for candidate in (root / "stock_search_history.xlsx", Path.cwd() / "stock_search_history.xlsx"):
        if candidate.exists():
            try:
                xl = pd.ExcelFile(candidate)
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


@st.cache_data(ttl=900, show_spinner=False)
def fetch_last_closes(tickers: Tuple[str, ...], allow_live: bool = True) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not allow_live or yf is None or not tickers:
        return out
    try:
        df = yf.download(list(tickers), period="10d", interval="1d", auto_adjust=True, progress=False, threads=False)
        if not df.empty and "Close" in df:
            closes = df["Close"].dropna(how="all")
            for tk in tickers:
                if tk in closes.columns:
                    series = closes[tk].dropna()
                    if not series.empty:
                        out[tk] = float(series.iloc[-1])
    except Exception:
        pass
    return out


def render_rs_regime_strip(default_ticker: str = "SHOP", key_prefix: str = "rs") -> str:
    hist = load_history_tickers()
    pool: List[str] = st.session_state.setdefault(f"{key_prefix}_pool", ["CSCO"])
    options = list(dict.fromkeys([default_ticker.upper()] + pool + CORE_UNIVERSE + hist))

    c1, c2, c3 = st.columns([1.5, 1.5, 0.8])
    selected = c1.selectbox("Ticker Option", options, index=0, key=f"{key_prefix}_select")
    typed = c2.text_input("Add Any Ticker", value="", placeholder="e.g. CSCO, ORCL", key=f"{key_prefix}_add").strip().upper()
    if c3.button("Load", key=f"{key_prefix}_btn") and typed:
        if typed not in pool:
            pool.insert(0, typed)
        st.session_state[f"{key_prefix}_select"] = typed
        selected = typed

    closes = fetch_last_closes(tuple(dict.fromkeys([selected, "SPY", "QQQ", "XLY", "XLP"])), True)
    px = closes.get(selected)
    px_txt = f"${px:,.2f}" if px is not None else "N/A"
    st.caption(f"RS & Regime Link · Active: **{selected}** ({px_txt}) · Full Command Center: `http://localhost:8507`")
    return selected
