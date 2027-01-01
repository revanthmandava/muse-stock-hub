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
    st.set_page_config(page_title="Mark Minervini SEPA & VCP Terminal", layout="wide")
except Exception:
    pass

st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: #fafafa; }
    .verdict-buy   { background-color: #064e3b; border: 2px solid #10b981; padding: 18px; border-radius: 10px; color: #ecfdf5; margin-bottom: 20px; }
    .verdict-watch { background-color: #78350f; border: 2px solid #f59e0b; padding: 18px; border-radius: 10px; color: #fef3c7; margin-bottom: 20px; }
    .verdict-avoid { background-color: #7f1d1d; border: 2px solid #ef4444; padding: 18px; border-radius: 10px; color: #fef2f2; margin-bottom: 20px; }
</style>
""", unsafe_allow_html=True)


def is_valid_num(val):
    return val is not None and pd.notna(val) and np.isfinite(float(val))


def fmt_price(val, fallback="N/A"):
    if not is_valid_num(val):
        return fallback
    return f"${float(val):.2f}"


def fmt_pct(val, plus=False, fallback="N/A"):
    if not is_valid_num(val):
        return fallback
    fval = float(val)
    return f"{fval:+.2f}%" if plus else f"{fval:.2f}%"


def _normalize_ohlcv(df):
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    if 'Close' not in out.columns:
        return pd.DataFrame()
    out = out.dropna(subset=['Close'])
    if 'High' not in out.columns:
        out['High'] = out['Close']
    if 'Low' not in out.columns:
        out['Low'] = out['Close']
    if 'Volume' not in out.columns:
        out['Volume'] = 0.0
    out['Volume'] = pd.to_numeric(out['Volume'], errors='coerce').fillna(0.0)
    return out


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_history_cached(symbol, period):
    df = pd.DataFrame()
    try:
        df = _normalize_ohlcv(yf.Ticker(symbol).history(period=period))
    except Exception:
        df = pd.DataFrame()

    if df.empty or len(df) < 200:
        try:
            dl = yf.download(
                symbol,
                period=period,
                interval="1d",
                progress=False,
                auto_adjust=True,
                threads=False
            )
            dl_norm = _normalize_ohlcv(dl)
            if len(dl_norm) > len(df):
                df = dl_norm
        except Exception:
            pass

    return df


def load_market_and_stock_data(symbol):
    df = _fetch_history_cached(symbol, "2y")
    if df.empty or len(df) < 200:
        _fetch_history_cached.clear()
        df = _fetch_history_cached(symbol, "2y")

    spy = _fetch_history_cached("SPY", "1y")
    qqq = _fetch_history_cached("QQQ", "1y")

    stock = yf.Ticker(symbol)
    try:
        info = stock.info or {}
    except Exception:
        info = {}
    try:
        q_income = stock.quarterly_income_stmt
        if q_income is None:
            q_income = pd.DataFrame()
    except Exception:
        q_income = pd.DataFrame()

    return df, spy, qqq, info, q_income


st.sidebar.title("SEPA Trade Configuration")
_active_tk = str(st.session_state.get("active_ticker") or "NVDA").strip().upper() or "NVDA"
if st.session_state.get("sepa_ticker_input") != _active_tk and st.session_state.get("_last_synced_ticker") == _active_tk:
    st.session_state["sepa_ticker_input"] = _active_tk
elif "sepa_ticker_input" not in st.session_state:
    st.session_state["sepa_ticker_input"] = _active_tk
def _sync_sepa_ticker_input() -> None:
    _v = str(st.session_state.get("sepa_ticker_input", "NVDA")).upper().strip() or "NVDA"
    st.session_state["sepa_ticker_input"] = _v
    st.session_state["active_ticker"] = _v
    st.session_state["portal_global_ticker"] = _v
    st.session_state["_last_synced_ticker"] = _v
ticker_symbol = st.sidebar.text_input("Ticker Symbol", key="sepa_ticker_input", on_change=_sync_sepa_ticker_input).upper().strip()
account_size = st.sidebar.number_input("Account Size ($)", min_value=1000, value=100000, step=5000)
risk_pct = st.sidebar.slider("Risk per Trade (%)", min_value=0.5, max_value=2.5, value=1.25, step=0.25)
max_pos_pct = st.sidebar.slider("Max Position Size (% of Account)", min_value=5.0, max_value=25.0, value=25.0, step=5.0)

if st.sidebar.button("🔄 Refresh Market Data"):
    _fetch_history_cached.clear()
    st.rerun()

if ticker_symbol:
    df, spy_df, qqq_df, info, q_income = load_market_and_stock_data(ticker_symbol)

    if df is None or df.empty or len(df) < 200 or not is_valid_num(df['Close'].iloc[-1]):
        rows_count = len(df) if df is not None else 0
        st.error(
            f"Insufficient or invalid historical data for {ticker_symbol} "
            f"(received {rows_count} valid trading days; need at least 200). "
            "Click 'Refresh Market Data' in the sidebar or check network/Yahoo Finance rate limits."
        )
    else:
        latest_date = df.index[-1].strftime("%Y-%m-%d")
        current_price = float(df['Close'].iloc[-1])
        prev_close = float(df['Close'].iloc[-2]) if len(df) > 1 and is_valid_num(df['Close'].iloc[-2]) else current_price
        pct_change = ((current_price - prev_close) / prev_close) * 100.0 if prev_close != 0 else 0.0

        def check_index_health(idx_df):
            if idx_df is None or idx_df.empty or len(idx_df) < 50 or not is_valid_num(idx_df['Close'].iloc[-1]):
                return False, 0, 0
            c = float(idx_df['Close'].iloc[-1])
            sma50_s = idx_df['Close'].rolling(50).mean()
            sma200_s = idx_df['Close'].rolling(200).mean()
            sma50 = float(sma50_s.iloc[-1]) if is_valid_num(sma50_s.iloc[-1]) else c
            sma200 = float(sma200_s.iloc[-1]) if is_valid_num(sma200_s.iloc[-1]) else sma50
            recent = idx_df.tail(25).copy()
            recent['ret'] = recent['Close'].pct_change()
            recent['vol_up'] = recent['Volume'] > recent['Volume'].shift(1)
            dist_days = int(len(recent[(recent['ret'] <= -0.002) & (recent['vol_up'])]))
            ftd_days = int(len(recent[(recent['ret'] >= 0.0125) & (recent['vol_up'])]))
            uptrend = (c > sma50) and (c > sma200) and (dist_days <= 5)
            return uptrend, dist_days, ftd_days

        spy_up, spy_dist, spy_ftd = check_index_health(spy_df)
        qqq_up, qqq_dist, qqq_ftd = check_index_health(qqq_df)

        if spy_up and qqq_up:
            market_verdict, market_color = "OK TO BUY (Confirmed Uptrend)", "🟢"
        elif spy_up or qqq_up:
            market_verdict, market_color = "BE CAUTIOUS (Split / Choppy Market)", "🟡"
        else:
            market_verdict, market_color = "STAY IN CASH (Market Correction)", "🔴"

        df['10sma'] = df['Close'].rolling(10).mean()
        df['21ema'] = df['Close'].ewm(span=21, adjust=False).mean()
        df['50sma'] = df['Close'].rolling(50).mean()
        df['150sma'] = df['Close'].rolling(150).mean()
        df['200sma'] = df['Close'].rolling(200).mean()
        df['vol_50ma'] = df['Volume'].rolling(50).mean()

        sma50 = float(df['50sma'].iloc[-1]) if is_valid_num(df['50sma'].iloc[-1]) else current_price
        sma150 = float(df['150sma'].iloc[-1]) if is_valid_num(df['150sma'].iloc[-1]) else current_price
        sma200 = float(df['200sma'].iloc[-1]) if is_valid_num(df['200sma'].iloc[-1]) else current_price

        sma200_1m_val = float(df['200sma'].iloc[-22]) if len(df) >= 22 and is_valid_num(df['200sma'].iloc[-22]) else sma200
        sma200_5m_val = float(df['200sma'].iloc[-105]) if len(df) >= 105 and is_valid_num(df['200sma'].iloc[-105]) else sma200
        slope_1m = sma200 - sma200_1m_val
        slope_5m = sma200 - sma200_5m_val

        high_52w = float(df['High'].tail(252).max()) if is_valid_num(df['High'].tail(252).max()) else current_price
        low_52w = float(df['Low'].tail(252).min()) if is_valid_num(df['Low'].tail(252).min()) else current_price
        pct_above_low = ((current_price - low_52w) / low_52w) * 100.0 if low_52w > 0 else 0.0
        pct_from_high = ((high_52w - current_price) / high_52w) * 100.0 if high_52w > 0 else 0.0

        if len(df) >= 252 and is_valid_num(df['Close'].iloc[-252]) and float(df['Close'].iloc[-252]) != 0:
            stock_1y_ret = ((current_price / float(df['Close'].iloc[-252])) - 1.0) * 100.0
        else:
            stock_1y_ret = 0.0

        if (
            spy_df is not None
            and not spy_df.empty
            and len(spy_df) > 1
            and is_valid_num(spy_df['Close'].iloc[-1])
            and is_valid_num(spy_df['Close'].iloc[0])
            and float(spy_df['Close'].iloc[0]) != 0
        ):
            spy_1y_ret = ((float(spy_df['Close'].iloc[-1]) / float(spy_df['Close'].iloc[0])) - 1.0) * 100.0
        else:
            spy_1y_ret = 0.0

        raw_rs = 70.0 + ((stock_1y_ret - spy_1y_ret) * 0.6)
        rs_proxy_score = int(np.clip(raw_rs if is_valid_num(raw_rs) else 70.0, 1, 99))

        if spy_df is not None and not spy_df.empty:
            aligned = pd.DataFrame({'stock': df['Close'], 'spy': spy_df['Close']}).dropna()
        else:
            aligned = pd.DataFrame()

        if len(aligned) >= 20 and float(aligned['spy'].iloc[-20]) != 0 and float(aligned['spy'].iloc[-1]) != 0:
            rs_now = float(aligned['stock'].iloc[-1]) / float(aligned['spy'].iloc[-1])
            rs_prev = float(aligned['stock'].iloc[-20]) / float(aligned['spy'].iloc[-20])
            rs_line_rising = rs_now > rs_prev
        else:
            rs_line_rising = False

        tt_rules = [
            ("1) Price > 150-day & 200-day SMA", f"{fmt_price(current_price)} vs {fmt_price(sma150)} / {fmt_price(sma200)}", (current_price > sma150) and (current_price > sma200)),
            ("2) 150-day SMA > 200-day SMA", f"{fmt_price(sma150)} vs {fmt_price(sma200)}", sma150 > sma200),
            ("3) 200-day SMA rising >= 1 mo", f"1M Slope: {slope_1m:+.2f} | 5M Slope: {slope_5m:+.2f}", slope_1m > 0),
            ("4) 50-day SMA > 150 & 200 SMA", f"{fmt_price(sma50)} vs {fmt_price(sma150)} / {fmt_price(sma200)}", (sma50 > sma150) and (sma50 > sma200)),
            ("5) Price >= 25% above 52w low", f"+{pct_above_low:.1f}% (Low: {fmt_price(low_52w)})", pct_above_low >= 25.0),
            ("6) Price within 25% of 52w high", f"-{pct_from_high:.1f}% (High: {fmt_price(high_52w)})", pct_from_high <= 25.0),
            ("7) RS Rank >= 70 & RS Line rising", f"Est. RS: {rs_proxy_score} | RS Line: {'Rising' if rs_line_rising else 'Flat/Down'}", (rs_proxy_score >= 70) and rs_line_rising),
            ("8) Price > 50-day SMA", f"{fmt_price(current_price)} vs {fmt_price(sma50)}", current_price > sma50),
        ]
        tt_passed = sum(1 for _, _, passed in tt_rules if passed)

        sma150_prev = float(df['150sma'].iloc[-20]) if len(df) >= 20 and is_valid_num(df['150sma'].iloc[-20]) else sma150
        if current_price > sma150 and (sma150 > sma150_prev) and current_price > sma50:
            weinstein_stage = "Stage 2 (Advancing Uptrend)"
        elif current_price > sma150 and (sma150 <= sma150_prev):
            weinstein_stage = "Stage 3 (Top / Distribution)"
        elif current_price < sma150 and (sma150 < sma150_prev):
            weinstein_stage = "Stage 4 (Declining Downtrend)"
        else:
            weinstein_stage = "Stage 1 (Basing / Accumulation)"

        base_window = df.tail(65).copy()
        base_start_date = base_window.index[0].strftime("%Y-%m-%d")
        raw_bh = base_window['High'].max()
        raw_bl = base_window['Low'].min()
        base_high = float(raw_bh) if is_valid_num(raw_bh) else current_price
        base_low = float(raw_bl) if is_valid_num(raw_bl) else current_price
        base_depth_pct = ((base_high - base_low) / base_high) * 100.0 if base_high > 0 else 0.0

        seg1 = base_window.iloc[0:25]
        seg2 = base_window.iloc[25:48]
        seg3 = base_window.iloc[48:] if len(base_window) > 48 else base_window

        def seg_pullback(seg):
            if seg is None or seg.empty:
                return 0.0
            h_raw = seg['High'].max()
            l_raw = seg['Low'].min()
            if not (is_valid_num(h_raw) and is_valid_num(l_raw)):
                return 0.0
            h, l = float(h_raw), float(l_raw)
            return ((h - l) / h) * 100.0 if h > 0 else 0.0

        pb1, pb2, pb3 = seg_pullback(seg1), seg_pullback(seg2), seg_pullback(seg3)
        is_contracting = (pb1 > pb2) and (pb2 >= pb3)

        vol_50d_avg = float(df['vol_50ma'].iloc[-1]) if is_valid_num(df['vol_50ma'].iloc[-1]) else 0.0
        vol_5d_raw = df['Volume'].tail(5).mean() if len(df) >= 5 else 0.0
        vol_5d_avg = float(vol_5d_raw) if is_valid_num(vol_5d_raw) else 0.0
        vol_dry_up_ratio = (vol_5d_avg / vol_50d_avg) if vol_50d_avg > 0 else 1.0

        seg3_high_raw = seg3['High'].max() if not seg3.empty else np.nan
        pivot_price = float(seg3_high_raw) if is_valid_num(seg3_high_raw) else current_price

        early_high_raw = df['High'].tail(10).max()
        early_cheat_price = float(early_high_raw) if is_valid_num(early_high_raw) else current_price

        max_chase_price = pivot_price * 1.05

        seg3_low_raw = seg3['Low'].min() if not seg3.empty else np.nan
        stop_loss_price = float(seg3_low_raw) if is_valid_num(seg3_low_raw) else pivot_price * 0.95
        if stop_loss_price >= pivot_price or stop_loss_price <= 0:
            stop_loss_price = pivot_price * 0.95

        risk_per_share = max(pivot_price - stop_loss_price, 0.01)
        stop_pct = (risk_per_share / pivot_price) * 100.0 if pivot_price > 0 else 0.0
        is_stop_valid = stop_pct <= 8.0

        dollar_risk_budget = account_size * (risk_pct / 100.0)
        shares_by_risk = int(dollar_risk_budget / risk_per_share) if risk_per_share > 0 else 0
        shares_by_cap = int((account_size * (max_pos_pct / 100.0)) / pivot_price) if pivot_price > 0 else 0
        final_shares = max(min(shares_by_risk, shares_by_cap), 0)
        final_position_value = final_shares * pivot_price
        final_position_pct = (final_position_value / account_size) * 100.0 if account_size > 0 else 0.0

        target_2r = pivot_price + (2.0 * risk_per_share)
        target_3r = pivot_price + (3.0 * risk_per_share)

        near_pivot = (current_price >= pivot_price * 0.97) and (current_price <= max_chase_price)
        if tt_passed == 8 and market_verdict.startswith("OK") and near_pivot and is_stop_valid:
            verdict_status, verdict_class = "BUY NOW (At Pivot)", "verdict-buy"
            verdict_reason = f"{ticker_symbol} passes 8/8 Trend Template rules in an uptrend and sits inside its VCP pivot zone ({fmt_price(pivot_price)}–{fmt_price(max_chase_price)})."
        elif tt_passed >= 7 and not market_verdict.startswith("STAY"):
            verdict_status, verdict_class = "WATCHLIST (Wait for Pivot / Tightening)", "verdict-watch"
            verdict_reason = f"{ticker_symbol} scores {tt_passed}/8 ({weinstein_stage}). Watch for high-volume breakout above {fmt_price(pivot_price)} (+40% vol)."
        else:
            verdict_status, verdict_class = "AVOID", "verdict-avoid"
            verdict_reason = f"{ticker_symbol} passes {tt_passed}/8 rules ({weinstein_stage}) or fails risk/market criteria."

        if HAS_TRACKER:
            log_search(
                ticker_symbol,
                f"SEPA {tt_passed}/8 ({verdict_status.split(' ')[0]})",
                pivot_price,
                target_3r,
                f"Minervini SEPA | Stop: {fmt_price(stop_loss_price)} ({stop_pct:.1f}%)"
            )

        h1, h2, h3 = st.columns([2, 2, 1])
        with h1:
            st.title(f"{ticker_symbol} — Minervini SEPA")
            st.caption(f"Data as of: {latest_date} | Stage: {weinstein_stage}")
        with h2:
            st.markdown(f"<br><h3>Trend Template: {tt_passed} / 8</h3>", unsafe_allow_html=True)
        with h3:
            st.metric("Current Price", fmt_price(current_price), fmt_pct(pct_change, plus=True))

        if HAS_TRACKER and st.sidebar.button(f"📥 Export {ticker_symbol} to Excel"):
            if log_search(ticker_symbol, f"SEPA {tt_passed}/8", pivot_price, target_3r, "Manual SEPA Export"):
                st.sidebar.success(f"Logged {ticker_symbol} to Excel!")

        st.markdown(f'<div class="{verdict_class}"><h2>VERDICT: {verdict_status}</h2><p>{verdict_reason}</p></div>', unsafe_allow_html=True)

        st.subheader("📌 Executive Trade Summary")
        summary_df = pd.DataFrame([{
            "Price": fmt_price(current_price),
            "Pivot (Buy)": fmt_price(pivot_price),
            "Max Chase (+5%)": fmt_price(max_chase_price),
            "Initial Stop": fmt_price(stop_loss_price),
            "Stop %": f"{stop_pct:.2f}% {'✅' if is_stop_valid else '⚠️ >8%'}",
            "Position Size": f"{final_shares} shs (${final_position_value:,.0f} / {final_position_pct:.1f}%)",
            "2R Target": fmt_price(target_2r),
            "3R Target": fmt_price(target_3r),
            "Trend Score": f"{tt_passed} / 8",
            "Stage": weinstein_stage
        }])
        st.dataframe(summary_df, width="stretch", hide_index=True)
        st.markdown("---")

        col_left, col_right = st.columns([1, 1.5])
        with col_left:
            st.subheader("1. Market Check (SPY & QQQ)")
            st.info(f"**Market Verdict:** {market_color} **{market_verdict}**")
            st.write(f"• **SPY:** {'Uptrend ✅' if spy_up else 'Downtrend ⚠️'} | Dist. Days (25d): **{spy_dist}** | FTDs: **{spy_ftd}**")
            st.write(f"• **QQQ:** {'Uptrend ✅' if qqq_up else 'Downtrend ⚠️'} | Dist. Days (25d): **{qqq_dist}** | FTDs: **{qqq_ftd}**")
            st.subheader("4. Base & VCP Structure (65-Day Window)")
            st.write(f"• **Base Start:** {base_start_date} | **Depth:** {base_depth_pct:.1f}%")
            st.write(f"• **Contractions:** T1: **{pb1:.1f}%** → T2: **{pb2:.1f}%** → T3: **{pb3:.1f}%** ({'Contracting ✅' if is_contracting else 'Loose ⚠️'})")
            st.write(f"• **5d vs 50d Volume:** {vol_dry_up_ratio:.2f}x | **Early Cheat:** {fmt_price(early_cheat_price)}")

        with col_right:
            st.subheader("2. Trend Template (8-Point Check)")
            st.dataframe(
                pd.DataFrame([{"Criterion": r, "Actual Value": v, "Status": "PASS ✅" if ok else "FAIL ❌"} for r, v, ok in tt_rules]),
                width="stretch",
                hide_index=True
            )

        st.markdown("---")
        t_col1, t_col2 = st.columns(2)
        sma10_last = float(df['10sma'].iloc[-1]) if is_valid_num(df['10sma'].iloc[-1]) else current_price
        ema21_last = float(df['21ema'].iloc[-1]) if is_valid_num(df['21ema'].iloc[-1]) else current_price

        with t_col1:
            st.subheader("5. Position Sizing & Risk Math")
            st.write(f"• **Account:** \${account_size:,.2f} | **Risk ({risk_pct}%):** \${dollar_risk_budget:,.2f}")
            st.write(f"• **Risk/Share:** {fmt_price(risk_per_share)} ({stop_pct:.2f}%) | **Breakout Vol (+40%):** {int(vol_50d_avg * 1.40):,}")
            st.write(f"• **Final Size:** **{final_shares} shares** (\${final_position_value:,.2f} / {final_position_pct:.1f}%)")
        with t_col2:
            st.subheader("6. Exit & Trailing Stop Protocol")
            st.write(f"• **Breakeven Stop ({fmt_price(pivot_price)}):** Move stop to entry at 1R ({fmt_price(pivot_price + risk_per_share)}).")
            st.write(f"• **Trailing Stop:** Trail under 10-day SMA ({fmt_price(sma10_last)}) or 21-day EMA ({fmt_price(ema21_last)}).")
            st.write(f"• **Weakness Exit:** Close below pivot or heavy-volume close below 50-day SMA ({fmt_price(sma50)}).")

        st.markdown("---")
        st.subheader("3. Fundamentals & Institutional Sponsorship")
        f1, f2, f3, f4 = st.columns(4)
        roe = info.get("returnOnEquity")
        profit_margin = info.get("profitMargins")
        inst_held = info.get("heldPercentInstitutions")
        rev_growth = info.get("revenueGrowth")
        earn_growth = info.get("earningsGrowth")

        f1.metric("ROE", f"{float(roe)*100:.1f}%" if is_valid_num(roe) else "N/A")
        f2.metric("Profit Margin", f"{float(profit_margin)*100:.1f}%" if is_valid_num(profit_margin) else "N/A")
        f3.metric("YoY Quarterly Rev Growth", f"{float(rev_growth)*100:.1f}%" if is_valid_num(rev_growth) else "N/A")
        f4.metric("Institutional Ownership", f"{float(inst_held)*100:.1f}% (check float)" if ("inst_held" in locals() and inst_held is not None and float(inst_held)*100 > 100.0) else f"{float(inst_held)*100:.1f}%" if is_valid_num(inst_held) else "N/A")

        last_50 = df.tail(50)
        up_vol_raw = last_50[last_50['Close'] > last_50['Close'].shift(1)]['Volume'].sum()
        down_vol_raw = last_50[last_50['Close'] < last_50['Close'].shift(1)]['Volume'].sum()
        up_vol = float(up_vol_raw) if is_valid_num(up_vol_raw) else 0.0
        down_vol = float(down_vol_raw) if is_valid_num(down_vol_raw) else 0.0
        ud_ratio = (up_vol / down_vol) if down_vol > 0 else 1.0
        st.write(f"• **50-Day Up/Down Volume Ratio:** **{ud_ratio:.2f}** | **YoY Earnings Growth:** {f'{float(earn_growth)*100:.1f}%' if is_valid_num(earn_growth) else 'N/A'}")

        if not q_income.empty:
            rows_to_show = [r for r in ["Total Revenue", "Net Income", "Diluted EPS"] if r in q_income.index]
            if rows_to_show:
                q_display = q_income.loc[rows_to_show].iloc[:, :4]
                q_display.columns = [c.strftime("%Y-%m-%d") if hasattr(c, "strftime") else str(c) for c in q_display.columns]
                st.dataframe(q_display, width="stretch")

        st.markdown("---")
        with st.expander("📊 View Search & Export History"):
            history_file_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "stock_search_history.xlsx"))
            if os.path.exists(history_file_path):
                st.dataframe(pd.read_excel(history_file_path), width="stretch")
                with open(history_file_path, "rb") as f:
                    st.download_button(
                        label="📥 Download Full Excel Sheet",
                        data=f,
                        file_name="stock_search_history.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
            else:
                st.info("No search history logged yet.")
# --- Standardized TRADE / NO TRADE Card ---
if "current_price" in locals() and "pivot_price" in locals() and "stop_loss_price" in locals() and "target_3r" in locals():
    _sepa_ok = bool(
        locals().get("tt_passed", 0) == 8
        and str(locals().get("market_verdict", "")).startswith("OK")
        and locals().get("near_pivot", False)
        and locals().get("is_stop_valid", False)
    )
    _base_depth = locals().get("base_depth_pct", locals().get("depth_pct", None))
    _base_ok = True if _base_depth is None else (float(_base_depth) <= 35.0)
    _fail_reasons = []
    if locals().get("tt_passed", 0) < 8:
        _fail_reasons.append(f"Trend Template {locals().get('tt_passed', 0)}/8")
    if not str(locals().get("market_verdict", "")).startswith("OK"):
        _fail_reasons.append(f"Market: {locals().get('market_verdict', 'N/A')}")
    if not locals().get("near_pivot", False):
        _fail_reasons.append("Outside pivot zone (-3% to +5%)")
    if not locals().get("is_stop_valid", False):
        _fail_reasons.append(f"Stop too wide ({float(locals().get('stop_pct', 0.0)):.1f}% > 8.0% max)")
    if not _base_ok:
        _fail_reasons.append(f"Base too deep ({float(_base_depth):.1f}% > 35.0% max)")
    _exact_reason = (
        "All SEPA rules passed — ready at pivot."
        if not _fail_reasons
        else "Blocked by: " + " | ".join(_fail_reasons)
    )
    _sepa_ok = bool(
        locals().get("tt_passed", 0) == 8
        and str(locals().get("market_verdict", "")).startswith("OK")
        and locals().get("near_pivot", False)
        and locals().get("is_stop_valid", False)
        and _base_ok
    )
    _render_trade_decision(
        symbol=ticker_symbol,
        strategy_name="Minervini SEPA",
        entry_price=float(pivot_price),
        stop_loss=float(stop_loss_price),
        target_price=float(target_3r),
        setup_passed=_sepa_ok,
        reason=_exact_reason,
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
