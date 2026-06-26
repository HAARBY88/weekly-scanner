"""
app.py — Streamlit web app for the Weekly Commodity-Equity Scanner
Run locally:  streamlit run app.py
Deploy:       Push to GitHub → connect to share.streamlit.io
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import date, datetime
import json
from pathlib import Path

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Weekly Scanner",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Import scanner logic ───────────────────────────────────────────────────────
# scanner.py must be in the same folder as app.py
try:
    import scanner as sc
except ImportError:
    st.error("scanner.py not found. Make sure it is in the same folder as app.py.")
    st.stop()

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 1rem; }
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        border: 1px solid #e9ecef;
        text-align: center;
    }
    .metric-num { font-size: 2rem; font-weight: 600; line-height: 1.1; }
    .metric-lbl { font-size: 0.78rem; color: #6c757d; margin-top: 4px; }
    .sig-buy  { background:#e8f5e9; border-left:4px solid #2e7d32; border-radius:0 8px 8px 0; padding:12px 16px; margin-bottom:12px; }
    .sig-sell { background:#fce4ec; border-left:4px solid #c62828; border-radius:0 8px 8px 0; padding:12px 16px; margin-bottom:12px; }
    .sig-hold { background:#fff8e1; border-left:4px solid #f57f17; border-radius:0 8px 8px 0; padding:12px 16px; margin-bottom:12px; }
    .sig-wait { background:#f5f5f5; border-left:4px solid #bdbdbd; border-radius:0 8px 8px 0; padding:12px 16px; margin-bottom:8px; opacity:0.85; }
    .impl-box { background:#e3f2fd; border-radius:8px; padding:12px 16px; margin-top:8px; font-family:monospace; font-size:0.85rem; }
    .tag { display:inline-block; background:#e0e0e0; border-radius:12px; padding:2px 10px; font-size:0.75rem; color:#444; margin-right:4px; }
    .tag-gold   { background:#fff8e1; color:#7b5800; }
    .tag-copper { background:#fce4ec; color:#880e4f; }
    .tag-gas    { background:#e8f5e9; color:#1b5e20; }
    .tag-oil    { background:#e3f2fd; color:#0d47a1; }
    h1 { font-size: 1.6rem !important; }
    .stButton > button { width: 100%; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────────────────────
THEME_TAG = {
    "Gold/miners":   '<span class="tag tag-gold">Gold</span>',
    "Copper/miners": '<span class="tag tag-copper">Copper</span>',
    "Gas/utilities": '<span class="tag tag-gas">Gas</span>',
    "Oil/majors":    '<span class="tag tag-oil">Oil</span>',
    "Oil/airlines":  '<span class="tag tag-oil">Oil</span>',
}

ACTION_EMOJI = {"BUY": "▲", "SELL": "▼", "HOLD": "◆", "WAIT": "·"}
ACTION_CSS   = {"BUY": "sig-buy", "SELL": "sig-sell", "HOLD": "sig-hold", "WAIT": "sig-wait"}
ACTION_COLOUR= {"BUY": "#2e7d32", "SELL": "#c62828", "HOLD": "#f57f17", "WAIT": "#9e9e9e"}

def zbar_html(z, max_z=4.0):
    if z is None:
        return ""
    pct   = min(abs(z) / max_z * 50, 50)
    left  = 50 - pct if z < 0 else 50
    color = "#2e7d32" if z < -2 else "#c62828" if z > 2 else "#9e9e9e"
    return f"""
    <div style="position:relative;height:6px;background:#e0e0e0;border-radius:3px;margin:6px 0 2px">
      <div style="position:absolute;left:{left}%;width:{pct}%;height:100%;background:{color};border-radius:3px"></div>
      <div style="position:absolute;left:50%;top:-2px;width:2px;height:10px;background:#999;border-radius:1px"></div>
    </div>
    <div style="display:flex;justify-content:space-between;font-size:0.7rem;color:#999">
      <span>−4  entry −2</span><span>0</span><span>exit +0.5  +4</span>
    </div>"""

def render_signal(r, capital):
    action = r["action"]
    name   = sc.EQUITY_NAMES.get(r["equity"], r["equity"])
    css    = ACTION_CSS[action]
    emoji  = ACTION_EMOJI[action]
    colour = ACTION_COLOUR[action]
    tag    = THEME_TAG.get(r["theme"], "")
    z      = r.get("z")
    r2     = r.get("r2")
    hl     = r.get("hl")
    reg    = r.get("reg", "")

    z_str  = f"z = {z:+.2f}" if z is not None else ""
    r2_str = f"R² = {r2:.3f}" if r2 else ""
    hl_str = f"OU = {hl}d"    if hl else ""

    impl_html = ""
    if action in ("BUY", "SELL"):
        instr = sc.t212(action, r["equity"], capital, z or 0)
        lines = instr.strip().split("\n")
        lines_html = "<br>".join(l.strip() for l in lines if l.strip())
        impl_html = f'<div class="impl-box">{lines_html}</div>'

    st.markdown(f"""
    <div class="{css}">
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:6px">
        <span style="font-size:1.1rem;font-weight:700;color:{colour}">{emoji} {action}</span>
        <span style="font-weight:600;font-size:1rem">{name}</span>
        {tag}
        <span style="margin-left:auto;font-size:0.8rem;color:#777">{r['equity']}</span>
      </div>
      <div style="font-size:0.85rem;color:#555;margin-bottom:4px">{r['reason']}</div>
      {f'<div style="font-size:0.8rem;color:#888">{z_str} &nbsp; {r2_str} &nbsp; {hl_str} &nbsp; {reg}</div>' if z_str else ""}
      {zbar_html(z) if z is not None else ""}
      {impl_html}
    </div>
    """, unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
if "results"    not in st.session_state: st.session_state.results    = None
if "last_run"   not in st.session_state: st.session_state.last_run   = None
if "positions"  not in st.session_state: st.session_state.positions  = sc.load_positions()
if "running"    not in st.session_state: st.session_state.running    = False

# ── Header ────────────────────────────────────────────────────────────────────
col_title, col_run = st.columns([3, 1])
with col_title:
    st.markdown("## 📊 Weekly Scanner")
    st.caption("10 UK stocks · Trading 212 ISA · Long-only · No shorting · No CFDs")
with col_run:
    st.markdown("<br>", unsafe_allow_html=True)
    capital = st.number_input("Capital (£)", min_value=100, max_value=500000,
                              value=5000, step=500, label_visibility="collapsed")

# ── Run button ────────────────────────────────────────────────────────────────
run_col, reset_col = st.columns([3, 1])
with run_col:
    run_clicked = st.button("🔍  Run scanner now", type="primary", use_container_width=True)
with reset_col:
    reset_clicked = st.button("↺  Reset positions", use_container_width=True)

if reset_clicked:
    if sc.POSITIONS_FILE.exists():
        sc.POSITIONS_FILE.unlink()
    st.session_state.positions = {}
    st.session_state.results   = None
    st.success("Position memory cleared.")

if run_clicked:
    st.session_state.running = True
    with st.spinner("Downloading prices and calculating signals..."):
        try:
            prices  = sc.fetch_prices()
            results = sc.run(capital=capital, dry_run=False,
                             prices_override=prices)
            st.session_state.results   = results
            st.session_state.last_run  = datetime.now().strftime("%d %b %Y  %H:%M")
            st.session_state.positions = sc.load_positions()
        except RuntimeError as e:
            st.error(f"Could not download prices: {e}")
            st.stop()
        except Exception as e:
            st.error(f"Unexpected error: {e}")
            st.stop()

# ── Last run timestamp ────────────────────────────────────────────────────────
if st.session_state.last_run:
    st.caption(f"Last run: {st.session_state.last_run}")

st.divider()

# ── Results ───────────────────────────────────────────────────────────────────
if st.session_state.results is None:
    # Show placeholder until first run
    st.info("👆  Press **Run scanner now** to fetch today's signals. Takes about 30 seconds.")

    st.markdown("#### What this scanner does")
    st.markdown("""
Each of the 10 stocks has a commodity driver — the raw material that most affects
its revenues or costs. The scanner measures how far each stock has drifted from its
normal relationship with that commodity (the **z-score**).

| Signal | Meaning |
|--------|---------|
| ▲ **BUY** | Stock is unusually cheap vs its commodity. Buy on Trading 212. |
| ▼ **SELL** | Spread has closed. Sell your position. |
| ◆ **HOLD** | You own this. Keep holding, not time to exit yet. |
| · **WAIT** | Nothing to do this week. |
""")

else:
    results = st.session_state.results
    positions = st.session_state.positions

    buys  = [r for r in results if r["action"] == "BUY"]
    sells = [r for r in results if r["action"] == "SELL"]
    holds = [r for r in results if r["action"] == "HOLD"]
    waits = [r for r in results if r["action"] == "WAIT"]

    # ── Summary metrics ───────────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-num" style="color:#2e7d32">{len(buys)}</div>
            <div class="metric-lbl">BUY signals</div></div>""", unsafe_allow_html=True)
    with m2:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-num" style="color:#c62828">{len(sells)}</div>
            <div class="metric-lbl">SELL signals</div></div>""", unsafe_allow_html=True)
    with m3:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-num" style="color:#f57f17">{len(holds)}</div>
            <div class="metric-lbl">Holding</div></div>""", unsafe_allow_html=True)
    with m4:
        deployed = len(positions)
        est_val  = int(deployed * capital * 0.05)
        st.markdown(f"""<div class="metric-card">
            <div class="metric-num">{deployed}</div>
            <div class="metric-lbl">Open positions (~£{est_val:,})</div></div>""",
            unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Action required ───────────────────────────────────────────────────────
    if buys or sells:
        st.markdown("### Action required today")
        for r in buys + sells:
            render_signal(r, capital)
    else:
        st.success("✓  No action required today. Check again on Wednesday.")

    # ── Holding ───────────────────────────────────────────────────────────────
    if holds:
        st.markdown("### Currently holding")
        for r in holds:
            render_signal(r, capital)

    # ── Watching ──────────────────────────────────────────────────────────────
    with st.expander(f"Watching — {len(waits)} pairs with no signal this week"):
        for r in waits:
            render_signal(r, capital)

    # ── Signal history table ──────────────────────────────────────────────────
    hist_path = Path("signal_history.csv")
    if hist_path.exists():
        with st.expander("Signal history"):
            hist = pd.read_csv(hist_path)
            action_only = hist[hist["action"].isin(["BUY","SELL"])].tail(30)
            if len(action_only):
                st.dataframe(
                    action_only[["date","equity","theme","action","z","r2","reason"]]
                    .sort_values("date", ascending=False),
                    use_container_width=True, hide_index=True,
                )
            else:
                st.caption("No BUY or SELL signals recorded yet.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "All 10 stocks are LSE-listed and ISA-eligible on Trading 212. "
    "This is a research tool, not financial advice. "
    "All investments can fall in value."
)
