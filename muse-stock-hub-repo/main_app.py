from typing import Optional
import streamlit as st

st.set_page_config(page_title="Master Stock Hub", layout="wide")

ALL_TICKER_INPUT_KEYS = (
    "tli_ticker_input",
    "venu_ticker_input",
    "levels_ticker_input",
    "dip_ticker_input",
    "sepa_ticker_input",
    "ep_ticker_input",
    "han_ticker_input",
    "jeremy_ticker_input",
    "chad_ticker_input",
    "danny_ticker_input",
)

def sync_global_ticker(ticker: Optional[str] = None) -> str:
    tk = str(
        ticker
        if ticker is not None
        else st.session_state.get("portal_global_ticker")
        or st.session_state.get("active_ticker")
        or "NVDA"
    ).strip().upper() or "NVDA"
    st.session_state["active_ticker"] = tk
    st.session_state["portal_global_ticker"] = tk
    st.session_state["_last_synced_ticker"] = tk
    st.session_state["_applied_global_ticker"] = tk
    pending = []
    for k in ALL_TICKER_INPUT_KEYS:
        try:
            st.session_state[k] = tk
        except Exception:
            pending.append(k)
    if pending:
        st.session_state["_pending_global_ticker"] = tk
        st.session_state["_pending_ticker_keys"] = pending
    else:
        st.session_state.pop("_pending_global_ticker", None)
        st.session_state.pop("_pending_ticker_keys", None)
    return tk

def _apply_portal_ticker_sync() -> str:
    raw = (
        st.session_state.get("portal_global_ticker")
        or st.session_state.get("active_ticker")
        or "NVDA"
    )
    tk = str(raw).strip().upper() or "NVDA"
    st.session_state["active_ticker"] = tk
    st.session_state["portal_global_ticker"] = tk
    st.session_state["_last_synced_ticker"] = tk
    if st.session_state.get("_applied_global_ticker") != tk:
        for k in ALL_TICKER_INPUT_KEYS:
            try:
                st.session_state[k] = tk
            except Exception:
                pass
        st.session_state["_applied_global_ticker"] = tk
        st.session_state["_ticker_epoch"] = int(st.session_state.get("_ticker_epoch", 0)) + 1
    return tk

def _render_portal_global_ticker_sidebar() -> None:
    current = str(
        st.session_state.get("portal_global_ticker")
        or st.session_state.get("active_ticker")
        or "NVDA"
    ).strip().upper() or "NVDA"
    st.session_state.setdefault("portal_global_ticker", current)
    with st.sidebar:
        st.markdown("### Global Ticker")
        col_in, col_btn = st.columns([3, 1])
        with col_in:
            typed = st.text_input(
                "Global Ticker",
                value=st.session_state["portal_global_ticker"],
                key="_portal_global_ticker_input",
                label_visibility="collapsed",
            )
        with col_btn:
            apply_clicked = st.button("Sync", key="_portal_global_ticker_sync_btn")
        norm = str(typed or "").strip().upper() or current
        if apply_clicked or norm != st.session_state.get("_last_synced_ticker"):
            sync_global_ticker(norm)
            if st.session_state.get("_pending_global_ticker"):
                st.rerun()
        st.caption(f"Active: `{st.session_state.get('active_ticker', norm)}`")

pages = {
    "Dashboards": [
        st.Page("lti-stock-dashboard/app.py", title="LTI Stock Dashboard", icon="📈", url_path="lti-stock"),
        st.Page("stock-levels-dashboard/app.py", title="Stock Levels Dashboard", icon="🎯", url_path="stock-levels"),
        st.Page("venu-stock-dashboard/app.py", title="Venu Stock Dashboard", icon="📊", url_path="venu-stock"),
        st.Page("dip-buying-dashboard/app.py", title="Dip Buying Dashboard", icon="🟢", url_path="dip-buying"),
        st.Page("minervini-sepa-dashboard/app.py", title="Minervini SEPA Dashboard", icon="⚡", url_path="minervini-sepa"),
        st.Page("stockbee-ep-dashboard/app.py", title="Stockbee EP Dashboard", icon="🚀", url_path="stockbee-ep"),
        st.Page("rs-regime-dashboard/app.py", title="RS & Regime Command Center", icon="📡", url_path="rs-regime"),
        st.Page("dicarlo_page.py", title="DiCarlo MTF System", icon="📐", url_path="dicarlo-mtf"),
        st.Page("splusplus_page.py", title="S++ Swing Scanner", icon="⚡", url_path="splusplus-swing"),
        st.Page("han_akamatsu_dashboard.py", title="Han Akamatsu (TA + Gamma)", icon="⚡", url_path="han-akamatsu"),
        st.Page("jeremy_dashboard.py", title="Jeremy Lefebvre (@HolySm...)", icon="💰", url_path="jeremy-lefebvre"),
        st.Page("chad_dashboard.py", title="chad. (@chad_ventures TA)", icon="📐", url_path="chad-ventures"),
        st.Page("danny_dashboard.py", title="Danny Cheng (Cycle & Ribb...)", icon="🌀", url_path="danny-cheng"),
    ]
}

pg = st.navigation(pages)
_render_portal_global_ticker_sidebar()
_ACTIVE_PORTAL_TICKER = _apply_portal_ticker_sync()
pg.run()
