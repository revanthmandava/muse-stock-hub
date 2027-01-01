import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
import sys
import os

import sys as _sys, os as _os
_ROOT_DIR = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
if _ROOT_DIR not in _sys.path:
    _sys.path.insert(0, _ROOT_DIR)
from trade_signal import render_trade_decision as _render_trade_decision


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
try:
    from tracker import log_search
    HAS_TRACKER = True
except ImportError:
    HAS_TRACKER = False

try:
    st.set_page_config(page_title="Buy Dips in Uptrends Analyzer", layout="wide")
except Exception:
    pass

st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: #fafafa; }
    .stage2-box { background-color: #064e3b; border: 2px solid #10b981; padding: 20px; border-radius: 10px; color: #ecfdf5; margin-bottom: 20px; }
    .stage4-box { background-color: #7f1d1d; border: 2px solid #ef4444; padding: 20px; border-radius: 10px; color: #fef2f2; margin-bottom: 20px; }
    .neutral-box { background-color: #1f2937; border: 2px solid #4b5563; padding: 20px; border-radius: 10px; color: #f3f4f6; margin-bottom: 20px; }
    .checklist-pass { background-color: #065f46; padding: 12px; border-radius: 8px; margin-bottom: 8px; color: #ecfdf5; font-weight: bold; }
    .checklist-fail { background-color: #991b1b; padding: 12px; border-radius: 8px; margin-bottom: 8px; color: #fef2f2; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

st.sidebar.title("Dip Buying Setup")
_active_tk = str(st.session_state.get("active_ticker") or "NVDA").strip().upper() or "NVDA"
if st.session_state.get("dip_ticker_input") != _active_tk and st.session_state.get("_last_synced_ticker") == _active_tk:
    st.session_state["dip_ticker_input"] = _active_tk
elif "dip_ticker_input" not in st.session_state:
    st.session_state["dip_ticker_input"] = _active_tk
def _sync_dip_ticker_input() -> None:
    _v = str(st.session_state.get("dip_ticker_input", "NVDA")).upper() or "NVDA"
    st.session_state["dip_ticker_input"] = _v
    st.session_state["active_ticker"] = _v
    st.session_state["portal_global_ticker"] = _v
    st.session_state["_last_synced_ticker"] = _v
ticker_symbol = st.sidebar.text_input("Enter Ticker Symbol", key="dip_ticker_input", on_change=_sync_dip_ticker_input).upper()

if ticker_symbol:
    ticker = yf.Ticker(ticker_symbol)
    df = ticker.history(period="2y")
    
    if df.empty:
        st.error("Invalid ticker symbol or no data available.")
    else:
        current_price = df['Close'].iloc[-1]
        prev_close = df['Close'].iloc[-2]
        pct_change = ((current_price - prev_close) / prev_close) * 100
        
        df['50_ma'] = df['Close'].rolling(window=50).mean()
        df['200_sma'] = df['Close'].rolling(window=200).mean()
        df['vol_ma'] = df['Volume'].rolling(window=20).mean()
        
        sma_200_val = df['200_sma'].iloc[-1]
        sma_50_val = df['50_ma'].iloc[-1]
        vol_ma_val = df['vol_ma'].iloc[-1]
        current_vol = df['Volume'].iloc[-1]
        
        sma_200_slope = sma_200_val - df['200_sma'].iloc[-10] if len(df) >= 210 else 0
        is_sma_rising = sma_200_slope > 0
        is_above_200 = current_price > sma_200_val
        
        distance_to_50ma = ((current_price - sma_50_val) / sma_50_val) * 100
        is_near_ma = abs(distance_to_50ma) <= 2.5
        is_light_volume = current_vol < vol_ma_val
        
        recent_low = df['Low'].tail(10).min()
        is_higher_lows = recent_low >= df['Low'].tail(30).min()
        
        if is_above_200 and is_sma_rising:
            market_state = "STAGE 2 UPTREND: BUY THE DIP 🟢"
            state_class = "stage2-box"
            grade = "A+ (Gift Dip)" if (is_near_ma and is_light_volume) else "A (Uptrend Watch)"
        elif not is_above_200 and not is_sma_rising:
            market_state = "STAGE 4 DOWNTREND: DIPS KEEP DIPPING 🔴"
            state_class = "stage4-box"
            grade = "D (Trap - Stay Away)"
        else:
            market_state = "TRANSITION / BASE BUILDING ⚪"
            state_class = "neutral-box"
            grade = "B (Neutral)"

        if HAS_TRACKER:
            log_search(
                ticker=ticker_symbol,
                grade=grade,
                entry_price=current_price,
                exit_price_target=sma_50_val * 1.08,
                notes=f"Dip Buying App: {market_state.split(':')[0]}"
            )

        col1, col2, col3 = st.columns([2, 2, 1])
        with col1:
            st.title(f"{ticker_symbol}")
        with col2:
            st.markdown(f"<h4>Status: {grade}</h4>", unsafe_allow_html=True)
        with col3:
            st.metric(label="Current Price", value=f"${current_price:.2f}", delta=f"{pct_change:+.2f}%")

        if HAS_TRACKER and st.sidebar.button(f"📥 Export {ticker_symbol} to Excel"):
            if log_search(ticker_symbol, grade, current_price, sma_50_val * 1.08, "Manual Dip Dashboard Export"):
                st.sidebar.success(f"Saved {ticker_symbol} to history!")

        st.markdown(f"""
        <div class="{state_class}">
            <h2>{market_state}</h2>
            <p><strong>Core Principle:</strong> The direction of the 200-day SMA ($<strong>{sma_200_val:.2f}</strong>, Slope: {'Rising 🟢' if is_sma_rising else 'Declining 🔴'}) decides if a dip is a gift or a trap.</p>
        </div>
        """, unsafe_allow_html=True)

        st.subheader("📋 Dip Buying Checklist")
        chk1, chk2 = st.columns(2)
        with chk1:
            st.markdown("### **Stage 2 Uptrend Criteria**")
            st.markdown("<div class='checklist-pass'>☑️ Price above a rising 200-day SMA</div>" if (is_above_200 and is_sma_rising) else "<div class='checklist-fail'>☒ Price NOT above a rising 200-day SMA</div>", unsafe_allow_html=True)
            st.markdown("<div class='checklist-pass'>☑️ Higher highs and higher lows structure</div>" if is_higher_lows else "<div class='checklist-fail'>☒ Lacking clean higher low structure</div>", unsafe_allow_html=True)
            st.markdown("<div class='checklist-pass'>☑️ Pullback on light volume to a rising MA</div>" if (is_near_ma and is_light_volume) else f"<div class='checklist-fail'>☒ Pullback criteria: Distance to 50MA is {distance_to_50ma:+.1f}% | Vol vs MA: {current_vol/vol_ma_val:.2f}x</div>", unsafe_allow_html=True)

        with chk2:
            st.markdown("### **Stage 4 Trap Warning**")
            st.markdown("<div class='checklist-fail'>⚠️ Below declining 200 SMA with lower highs & lower lows = Stage 4. Stay away!</div>" if (not is_above_200 and not is_sma_rising) else "<div class='checklist-pass'>🟢 Clear of Stage 4 Bear Trap Conditions</div>", unsafe_allow_html=True)

        st.markdown("---")
        st.subheader("📊 Key Technical Metrics")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("200-Day SMA", f"${sma_200_val:.2f}")
        m2.metric("50-Day MA", f"${sma_50_val:.2f}")
        m3.metric("Distance to 50 MA", f"{distance_to_50ma:+.2f}%")
        m4.metric("Volume vs 20d Avg", f"{current_vol / vol_ma_val:.2f}x")

        st.markdown("---")
        with st.expander("📊 View Search & Export History"):
            history_file_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "stock_search_history.xlsx"))
            if os.path.exists(history_file_path):
                st.dataframe(pd.read_excel(history_file_path), width="stretch")
                with open(history_file_path, "rb") as f:
                    st.download_button("📥 Download Full Excel Sheet", data=f, file_name="stock_search_history.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            else:
                st.info("No search history logged yet.")
# --- Standardized TRADE / NO TRADE Card ---
if "df" in locals() and not df.empty and "Close" in df.columns:
    _sym = str(locals().get("ticker_symbol") or locals().get("ticker") or "TICKER")
    _px = float(df["Close"].iloc[-1])
    _ema21 = float(df["Close"].ewm(span=21, adjust=False).mean().iloc[-1])
    _sma200 = float(df["Close"].rolling(200).mean().iloc[-1]) if len(df) >= 200 else _px * 0.9
    _stop_px = min(_px * 0.94, _sma200 * 0.98) if (_sma200 == _sma200 and _px > _sma200) else _px * 0.93
    _risk_px = max(_px - _stop_px, _px * 0.01)
    _target_px = _px + (2.5 * _risk_px)
    _near_dip = (_px <= _ema21 * 1.03) and (_px >= _sma200 * 0.98)
    _render_trade_decision(
        symbol=_sym,
        strategy_name="Dip Buying",
        entry_price=_px,
        stop_loss=_stop_px,
        target_price=_target_px,
        setup_passed=_near_dip,
        reason="Pullback near 21 EMA inside broader uptrend." if _near_dip else "Not an optimal 21 EMA pullback entry.",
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
