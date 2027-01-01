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


# Ensure root folder is in path to import shared tracker
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
try:
    from tracker import log_search
    HAS_TRACKER = True
except ImportError:
    HAS_TRACKER = False

# Streamlit Page Config
try:
    st.set_page_config(page_title="Stock Levels & Bounce Analysis", layout="wide")
except Exception:
    pass

# Custom Styling for Granular Grade Badges
st.markdown("""
<style>
    .grade-aplus { background-color: #047857; color: white; padding: 4px 12px; border-radius: 6px; font-weight: bold; font-size: 16px; }
    .grade-a     { background-color: #059669; color: white; padding: 4px 12px; border-radius: 6px; font-weight: bold; font-size: 16px; }
    .grade-bplus { background-color: #1d4ed8; color: white; padding: 4px 12px; border-radius: 6px; font-weight: bold; font-size: 16px; }
    .grade-b     { background-color: #2563eb; color: white; padding: 4px 12px; border-radius: 6px; font-weight: bold; font-size: 16px; }
    .grade-cplus { background-color: #b45309; color: white; padding: 4px 12px; border-radius: 6px; font-weight: bold; font-size: 16px; }
    .grade-c     { background-color: #d97706; color: white; padding: 4px 12px; border-radius: 6px; font-weight: bold; font-size: 16px; }
    .grade-d     { background-color: #dc2626; color: white; padding: 4px 12px; border-radius: 6px; font-weight: bold; font-size: 16px; }
</style>
""", unsafe_allow_html=True)

# Function to calculate Anchored VWAP (with timezone handling)
def calc_avwap(df, start_date):
    start_ts = pd.to_datetime(start_date)
    if df.index.tz is not None:
        start_ts = start_ts.tz_localize(df.index.tz)
         
    df_sub = df[df.index >= start_ts]
    if df_sub.empty:
        return np.nan
    pv = (df_sub['Close'] * df_sub['Volume']).cumsum()
    vol = df_sub['Volume'].cumsum()
    return (pv / vol).iloc[-1]

# Function to calculate bounce history
def compute_bounce_record(df, level_series):
    if level_series is None or df.empty:
        return 0, 0, 0.0
    
    touches = (np.abs(df['Close'] - level_series) / level_series) <= 0.01
    touch_indices = np.where(touches)[0]
    
    total_touches = len(touch_indices)
    if total_touches == 0:
        return 0, 0, 0.0
    
    wins = 0
    for idx in touch_indices:
        if idx + 21 < len(df):
            price_then = df['Close'].iloc[idx]
            price_future = df['Close'].iloc[idx + 21]
            if price_future > price_then:
                wins += 1
                 
    win_rate = (wins / total_touches) * 100 if total_touches > 0 else 0
    return wins, total_touches, win_rate

# Sidebar controls
st.sidebar.title("Configuration")
_active_tk = str(st.session_state.get("active_ticker") or "PLTR").strip().upper() or "PLTR"
if st.session_state.get("levels_ticker_input") != _active_tk and st.session_state.get("_last_synced_ticker") == _active_tk:
    st.session_state["levels_ticker_input"] = _active_tk
elif "levels_ticker_input" not in st.session_state:
    st.session_state["levels_ticker_input"] = _active_tk
def _sync_levels_ticker_input() -> None:
    _v = str(st.session_state.get("levels_ticker_input", "PLTR")).upper() or "PLTR"
    st.session_state["levels_ticker_input"] = _v
    st.session_state["active_ticker"] = _v
    st.session_state["portal_global_ticker"] = _v
    st.session_state["_last_synced_ticker"] = _v
ticker_symbol = st.sidebar.text_input("Enter Ticker Symbol", key="levels_ticker_input", on_change=_sync_levels_ticker_input).upper()

if ticker_symbol:
    ticker = yf.Ticker(ticker_symbol)
    df = ticker.history(period="5y")
    
    if df.empty:
        st.error("Invalid ticker symbol or no data available.")
    else:
        # Current Price Calculations
        current_price = df['Close'].iloc[-1]
        prev_close = df['Close'].iloc[-2]
        pct_change = ((current_price - prev_close) / prev_close) * 100
         
        # Calculate Indicators & Rolling Fibonacci Series for backtesting
        df['9ema'] = df['Close'].ewm(span=9, adjust=False).mean()
        df['21ema'] = df['Close'].ewm(span=21, adjust=False).mean()
        df['50ma'] = df['Close'].rolling(window=50).mean()
        df['100ma'] = df['Close'].rolling(window=100).mean()
        df['200ma'] = df['Close'].rolling(window=200).mean()
         
        # Rolling 52-week High/Low for historical Fibonacci backtesting
        df['roll_high'] = df['High'].rolling(window=252, min_periods=50).max()
        df['roll_low'] = df['Low'].rolling(window=252, min_periods=50).min()
        df['roll_range'] = df['roll_high'] - df['roll_low']
         
        df['fib_1618'] = df['roll_low'] + (df['roll_range'] * 1.618)
        df['fib_1272'] = df['roll_low'] + (df['roll_range'] * 1.272)
        df['fib_0236'] = df['roll_high'] - (df['roll_range'] * 0.236)
        df['fib_0382'] = df['roll_high'] - (df['roll_range'] * 0.382)
        df['fib_0500'] = df['roll_high'] - (df['roll_range'] * 0.500)
        df['fib_0618'] = df['roll_high'] - (df['roll_range'] * 0.618)
        df['fib_0786'] = df['roll_high'] - (df['roll_range'] * 0.786)
         
        # Current snapshot values for display table
        low_52w = df['Low'].tail(252).min()
        high_52w = df['High'].tail(252).max()
        low_3m = df['Low'].tail(63).min()
         
        fib_range = high_52w - low_52w
        fib_1618_val = low_52w + (fib_range * 1.618)
        fib_1272_val = low_52w + (fib_range * 1.272)
        fib_0786_val = high_52w - (fib_range * 0.786)
        fib_0618_val = high_52w - (fib_range * 0.618)
        fib_0500_val = high_52w - (fib_range * 0.500)
        fib_0382_val = high_52w - (fib_range * 0.382)
        fib_0236_val = high_52w - (fib_range * 0.236)
         
        # AVWAPs
        current_year = datetime.now().year
        ytd_avwap = calc_avwap(df, f"{current_year}-01-01")
        tariff_avwap = calc_avwap(df, "2018-03-01")
        covid_avwap = calc_avwap(df, "2020-03-15")
         
        levels_data = [
            {"Line": "Fib 1.618 (Ext)", "Level": fib_1618_val, "Series": df['fib_1618'], "Type": "Overhead"},
            {"Line": "Fib 1.272 (Ext)", "Level": fib_1272_val, "Series": df['fib_1272'], "Type": "Overhead"},
            {"Line": "Fib 0.236 (Ret)", "Level": fib_0236_val, "Series": df['fib_0236'], "Type": "Retracement"},
            {"Line": "Fib 0.382 (Ret)", "Level": fib_0382_val, "Series": df['fib_0382'], "Type": "Retracement"},
            {"Line": "9ema", "Level": df['9ema'].iloc[-1], "Series": df['9ema'], "Type": "Dynamic"},
            {"Line": "Fib 0.500 (Ret)", "Level": fib_0500_val, "Series": df['fib_0500'], "Type": "Retracement"},
            {"Line": "21ema", "Level": df['21ema'].iloc[-1], "Series": df['21ema'], "Type": "Dynamic"},
            {"Line": "Fib 0.618 (Ret)", "Level": fib_0618_val, "Series": df['fib_0618'], "Type": "Retracement"},
            {"Line": "50ma", "Level": df['50ma'].iloc[-1], "Series": df['50ma'], "Type": "Dynamic"},
            {"Line": "Fib 0.786 (Ret)", "Level": fib_0786_val, "Series": df['fib_0786'], "Type": "Retracement"},
            {"Line": "100ma", "Level": df['100ma'].iloc[-1], "Series": df['100ma'], "Type": "Dynamic"},
            {"Line": "3-month low", "Level": low_3m, "Series": None, "Type": "Recent low"},
            {"Line": "YTD Avwap", "Level": ytd_avwap, "Series": None, "Type": "Dynamic"},
            {"Line": "200ma", "Level": df['200ma'].iloc[-1], "Series": df['200ma'], "Type": "Dynamic"},
            {"Line": "Tariff Avwap", "Level": tariff_avwap, "Series": None, "Type": "Dynamic"},
            {"Line": "Covid Avwap", "Level": covid_avwap, "Series": None, "Type": "Dynamic"},
            {"Line": "52-week low", "Level": low_52w, "Series": None, "Type": "Recent low"},
            {"Line": "Price now", "Level": current_price, "Series": None, "Type": "Current Price"}
        ]
         
        total_win_rate_sum = 0
        valid_indicators = 0
         
        for item in levels_data:
            item["From Price %"] = ((item["Level"] - current_price) / current_price) * 100
             
            if item["Series"] is not None:
                wins, total, win_rate = compute_bounce_record(df, item["Series"])
                item["Bounce Record"] = "Mostly bounces" if win_rate >= 60 else "50/50" if win_rate >= 45 else "Weak"
                item["Win Rate %"] = f"{win_rate:.0f}%"
                item["Times Up"] = f"{wins} of {total}"
                if total > 0:
                    total_win_rate_sum += win_rate
                    valid_indicators += 1
            else:
                item["Bounce Record"] = item["Type"]
                item["Win Rate %"] = "-"
                item["Times Up"] = "-"

        # Granular Grading Calculation
        avg_win_rate = (total_win_rate_sum / valid_indicators) if valid_indicators > 0 else 50
        above_200ma = current_price > df['200ma'].iloc[-1]
        above_50ma = current_price > df['50ma'].iloc[-1]
         
        score = avg_win_rate
        if above_200ma: score += 5
        if above_50ma: score += 3

        if score >= 65:
            stock_grade, grade_class = "Grade A+", "grade-aplus"
        elif score >= 60:
            stock_grade, grade_class = "Grade A", "grade-a"
        elif score >= 56:
            stock_grade, grade_class = "Grade B+", "grade-bplus"
        elif score >= 52:
            stock_grade, grade_class = "Grade B", "grade-b"
        elif score >= 48:
            stock_grade, grade_class = "Grade C+", "grade-cplus"
        elif score >= 44:
            stock_grade, grade_class = "Grade C", "grade-c"
        else:
            stock_grade, grade_class = "Grade D", "grade-d"

        levels_df = pd.DataFrame(levels_data)
        levels_df = levels_df.sort_values(by="Level", ascending=False).reset_index(drop=True)
         
        above = levels_df[levels_df["Level"] > current_price].sort_values("Level", ascending=True)
        below = levels_df[levels_df["Level"] < current_price].sort_values("Level", ascending=False)
         
        nearest_above = above.iloc[0] if not above.empty else None
        nearest_below = below.iloc[0] if not below.empty else None

        # --- AUTOMATIC EXCEL LOGGING ---
        if HAS_TRACKER:
            log_search(
                ticker=ticker_symbol,
                grade=stock_grade,
                entry_price=current_price,
                exit_price_target=nearest_above['Level'] if nearest_above is not None else None,
                notes="Stock Levels Dashboard Search Log"
            )

        # --- UI DISPLAY ---
        header_col1, header_col2, header_col3 = st.columns([1, 2, 1])
        with header_col1:
            st.title(f"{ticker_symbol}")
        with header_col2:
            st.markdown(f"<br><span class='{grade_class}'>{stock_grade}</span>", unsafe_allow_html=True)
        with header_col3:
            st.metric(label="Current Price", value=f"${current_price:.2f}", delta=f"{pct_change:+.2f}%")

        # Sidebar Manual Export Button
        if HAS_TRACKER:
            if st.sidebar.button(f"📥 Export {ticker_symbol} to Excel"):
                success = log_search(
                    ticker=ticker_symbol,
                    grade=stock_grade,
                    entry_price=current_price,
                    exit_price_target=nearest_above['Level'] if nearest_above is not None else None,
                    notes="Manual Sidebar Export"
                )
                if success:
                    st.sidebar.success(f"Saved {ticker_symbol} to history Excel!")
                else:
                    st.sidebar.error("Failed to write to Excel.")
         
        st.subheader("Key Insights")
        bullets = []
        bullets.append(f"• Current price for **{ticker_symbol}** is **${current_price:.2f}** ({pct_change:+.1f}% from previous close).")
        if nearest_below is not None:
            bullets.append(f"• The nearest line **below** price is **{nearest_below['Line']}** at **${nearest_below['Level']:.2f}** ({nearest_below['From Price %']:.1f}% below).")
        if nearest_below is not None and nearest_below['Times Up'] != "-":
            bullets.append(f"• **{ticker_symbol}** has closed near its {nearest_below['Line']} {nearest_below['Times Up'].split(' of ')[1]} times. Buying at this line yielded positive 1-month returns **{nearest_below['Win Rate %']}** of the time.")
        if nearest_above is not None:
            bullets.append(f"• The nearest line **above** price is **{nearest_above['Line']}** at **${nearest_above['Level']:.2f}** ({nearest_above['From Price %']:.1f}% above).")
             
        for b in bullets:
            st.write(b)
             
        st.markdown("---")
         
        st.subheader("Technical Levels & Bounce Record Breakdown")
         
        display_df = levels_df[["Line", "Level", "From Price %", "Bounce Record", "Win Rate %", "Times Up"]].copy()
        display_df["Level"] = display_df["Level"].apply(lambda x: f"${x:.2f}")
        display_df["From Price %"] = levels_df["From Price %"].apply(lambda x: f"{x:+.1f}%")
         
        st.dataframe(display_df, width="stretch")

        st.markdown("---")

        # --- SEARCH HISTORY VIEWER IN BROWSER ---
        with st.expander("📊 View Search & Export History"):
            history_file_path = os.path.expanduser("~/Desktop/stockanalysis/stock_search_history.xlsx")
            
            if os.path.exists(history_file_path):
                history_df = pd.read_excel(history_file_path)
                st.dataframe(history_df, width="stretch")
                
                with open(history_file_path, "rb") as f:
                    st.download_button(
                        label="📥 Download Full Excel Sheet",
                        data=f,
                        file_name="stock_search_history.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
            else:
                st.info("No search history logged yet. Search for a ticker above to create your first log entry!")
# --- Standardized TRADE / NO TRADE Card ---
if "df" in locals() and not df.empty and "Close" in df.columns:
    _sym = str(locals().get("ticker_symbol") or locals().get("ticker") or "TICKER")
    _px = float(df["Close"].iloc[-1])
    _sup_raw = df["Low"].tail(20).min() if "Low" in df.columns else _px * 0.95
    _res_raw = df["High"].tail(60).max() if "High" in df.columns else _px * 1.12
    _stop_px = float(_sup_raw) * 0.99 if (_sup_raw == _sup_raw) else _px * 0.94
    _target_px = float(_res_raw) if (_res_raw == _res_raw and float(_res_raw) > _px * 1.05) else _px * 1.15
    _ok = bool(_px >= float(_sup_raw) and (_target_px - _px) >= 2.0 * max(_px - _stop_px, 0.01))
    _render_trade_decision(
        symbol=_sym,
        strategy_name="Stock Levels",
        entry_price=_px,
        stop_loss=_stop_px,
        target_price=_target_px,
        setup_passed=_ok,
        reason="Holding above near-term support with 2R+ room to resistance." if _ok else "Insufficient room to resistance or support breakdown.",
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
