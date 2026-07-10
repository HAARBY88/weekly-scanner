"""
app.py — Weekly Scanner with Trade Journal
Run locally: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import date, datetime
import json
from pathlib import Path

st.set_page_config(
    page_title="Weekly Scanner",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

try:
    import scanner as sc
except ImportError:
    st.error("scanner.py not found. Make sure it is in the same folder as app.py.")
    st.stop()

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.block-container{padding-top:1.5rem;padding-bottom:1rem}
.metric-card{background:#f8f9fa;border-radius:10px;padding:1rem 1.2rem;
  border:1px solid #e9ecef;text-align:center}
.metric-num{font-size:2rem;font-weight:600;line-height:1.1}
.metric-lbl{font-size:0.78rem;color:#6c757d;margin-top:4px}
.sig-buy{background:#e8f5e9;border-left:4px solid #2e7d32;
  border-radius:0 8px 8px 0;padding:12px 16px;margin-bottom:12px}
.sig-sell{background:#fce4ec;border-left:4px solid #c62828;
  border-radius:0 8px 8px 0;padding:12px 16px;margin-bottom:12px}
.sig-hold{background:#fff8e1;border-left:4px solid #f57f17;
  border-radius:0 8px 8px 0;padding:12px 16px;margin-bottom:12px}
.sig-wait{background:#f5f5f5;border-left:4px solid #bdbdbd;
  border-radius:0 8px 8px 0;padding:12px 16px;margin-bottom:8px;opacity:.85}
.impl-box{background:#e3f2fd;border-radius:8px;padding:12px 16px;
  margin-top:8px;font-family:monospace;font-size:.85rem}
.tag{display:inline-block;background:#e0e0e0;border-radius:12px;
  padding:2px 10px;font-size:.75rem;color:#444;margin-right:4px}
.tag-gold{background:#fff8e1;color:#7b5800}
.tag-copper{background:#fce4ec;color:#880e4f}
.tag-gas{background:#e8f5e9;color:#1b5e20}
.tag-oil{background:#e3f2fd;color:#0d47a1}
.pnl-pos{color:#2e7d32;font-weight:600}
.pnl-neg{color:#c62828;font-weight:600}
.pnl-zero{color:#555}
.trade-open{background:#e8f5e9;border-radius:8px;padding:10px 14px;margin-bottom:8px}
.trade-closed{background:#f5f5f5;border-radius:8px;padding:10px 14px;margin-bottom:8px}
h1{font-size:1.6rem!important}
</style>
""", unsafe_allow_html=True)

# ── Trade journal file ────────────────────────────────────────────────────────
JOURNAL_FILE = Path("trade_journal.json")

def load_journal():
    if JOURNAL_FILE.exists():
        return json.loads(JOURNAL_FILE.read_text())
    return []

def save_journal(trades):
    JOURNAL_FILE.write_text(json.dumps(trades, indent=2, default=str))

# ── Helpers ───────────────────────────────────────────────────────────────────
THEME_TAG = {
    "Gold/miners":   '<span class="tag tag-gold">Gold</span>',
    "Copper/miners": '<span class="tag tag-copper">Copper</span>',
    "Gas/utilities": '<span class="tag tag-gas">Gas</span>',
    "Oil/majors":    '<span class="tag tag-oil">Oil</span>',
}
ACTION_CSS    = {"BUY":"sig-buy","SELL":"sig-sell","HOLD":"sig-hold","WAIT":"sig-wait"}
ACTION_COLOUR = {"BUY":"#2e7d32","SELL":"#c62828","HOLD":"#f57f17","WAIT":"#9e9e9e"}
ACTION_EMOJI  = {"BUY":"▲","SELL":"▼","HOLD":"◆","WAIT":"·"}

def zbar_html(z, max_z=4.0):
    if z is None: return ""
    pct   = min(abs(z)/max_z*50, 50)
    left  = 50-pct if z < 0 else 50
    color = "#2e7d32" if z < -2 else "#c62828" if z > 2 else "#9e9e9e"
    return f"""<div style="position:relative;height:6px;background:#e0e0e0;
      border-radius:3px;margin:6px 0 2px">
      <div style="position:absolute;left:{left}%;width:{pct}%;height:100%;
        background:{color};border-radius:3px"></div>
      <div style="position:absolute;left:50%;top:-2px;width:2px;height:10px;
        background:#999;border-radius:1px"></div></div>
      <div style="display:flex;justify-content:space-between;font-size:.7rem;color:#999">
      <span>-4  entry -2</span><span>0</span><span>exit +0.5  +4</span></div>"""

def render_signal(r, capital):
    action = r["action"]
    name   = sc.EQUITY_NAMES.get(r["equity"], r["equity"])
    css    = ACTION_CSS[action]
    colour = ACTION_COLOUR[action]
    emoji  = ACTION_EMOJI[action]
    tag    = THEME_TAG.get(r["theme"], "")
    z      = r.get("z")
    r2     = r.get("r2")
    hl     = r.get("hl")
    reg    = r.get("reg","")
    zs     = f"z = {z:+.2f}" if z is not None else ""
    r2s    = f"R2 = {r2:.3f}" if r2 else ""
    hls    = f"OU = {hl}d"    if hl else ""
    impl_html = ""
    if action in ("BUY","SELL"):
        instr = sc.t212(action, r["equity"], capital, z or 0)
        lines = instr.strip().split("\n")
        lines_html = "<br>".join(l.strip() for l in lines if l.strip())
        impl_html = f'<div class="impl-box">{lines_html}</div>'
    st.markdown(f"""<div class="{css}">
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:6px">
        <span style="font-size:1.1rem;font-weight:700;color:{colour}">{emoji} {action}</span>
        <span style="font-weight:600;font-size:1rem">{name}</span>
        {tag}
        <span style="margin-left:auto;font-size:.8rem;color:#777">{r['equity']}</span>
      </div>
      <div style="font-size:.85rem;color:#555;margin-bottom:4px">{r['reason']}</div>
      {f'<div style="font-size:.8rem;color:#888">{zs} &nbsp; {r2s} &nbsp; {hls} &nbsp; {reg}</div>' if zs else ""}
      {zbar_html(z) if z is not None else ""}
      {impl_html}
    </div>""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [
    ("results", None), ("last_run", None),
    ("positions", sc.load_positions()), ("journal", load_journal()),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("## 📊 Weekly Scanner")
st.caption("10 UK stocks · Trading 212 ISA · Long-only · No shorting · No CFDs")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_signals, tab_journal, tab_backtest, tab_history = st.tabs([
    "📡  Signals", "📝  Trade journal", "🔬  Backtest", "📈  History"
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — SIGNALS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_signals:
    col_cap, col_btn, col_reset = st.columns([2, 2, 1])
    with col_cap:
        capital = st.number_input(
            "Your capital (£)", min_value=100, max_value=500000,
            value=5000, step=500
        )
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        run_clicked = st.button(
            "🔍  Run scanner now", type="primary", width='stretch'
        )
    with col_reset:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("↺  Reset", width='stretch'):
            if sc.POSITIONS_FILE.exists():
                sc.POSITIONS_FILE.unlink()
            st.session_state.positions = {}
            st.session_state.results   = None
            st.success("Position memory cleared.")

    if run_clicked:
        with st.spinner("Downloading prices and calculating signals..."):
            try:
                prices  = sc.fetch_prices()
                results = sc.run(
                    capital=capital, dry_run=False,
                    prices_override=prices
                )
                st.session_state.results   = results
                st.session_state.last_run  = datetime.now().strftime(
                    "%d %b %Y  %H:%M"
                )
                st.session_state.positions = sc.load_positions()
            except RuntimeError as e:
                st.error(f"Could not download prices: {e}")
            except Exception as e:
                st.error(f"Unexpected error: {e}")

    if st.session_state.last_run:
        st.caption(f"Last run: {st.session_state.last_run}")

    st.divider()

    if st.session_state.results is None:
        st.info("👆  Press **Run scanner now** to fetch today's signals. Takes about 30 seconds.")
        st.markdown("""
#### Signal guide
| Signal | Meaning |
|--------|---------|
| ▲ **BUY** | Stock cheap vs commodity — buy on Trading 212 |
| ▼ **SELL** | Spread closed — sell your position |
| ◆ **HOLD** | Still holding — not time to exit yet |
| · **WAIT** | Nothing to do this week |
""")
    else:
        results   = st.session_state.results
        positions = st.session_state.positions
        buys  = [r for r in results if r["action"]=="BUY"]
        sells = [r for r in results if r["action"]=="SELL"]
        holds = [r for r in results if r["action"]=="HOLD"]
        waits = [r for r in results if r["action"]=="WAIT"]

        m1,m2,m3,m4 = st.columns(4)
        for col, val, lbl, colour in [
            (m1, len(buys),  "BUY signals",  "#2e7d32"),
            (m2, len(sells), "SELL signals", "#c62828"),
            (m3, len(holds), "Holding",      "#f57f17"),
            (m4, len(positions), "Positions open", "#1565c0"),
        ]:
            with col:
                st.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-num" style="color:{colour}">{val}</div>'
                    f'<div class="metric-lbl">{lbl}</div></div>',
                    unsafe_allow_html=True
                )
        st.markdown("<br>", unsafe_allow_html=True)

        if buys or sells:
            st.markdown("### Action required today")
            for r in buys+sells:
                render_signal(r, capital)
        else:
            st.success("✓  No action required today.")

        if holds:
            st.markdown("### Currently holding")
            for r in holds:
                render_signal(r, capital)

        with st.expander(f"Watching — {len(waits)} pairs, no signal"):
            for r in waits:
                render_signal(r, capital)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — TRADE JOURNAL
# ═══════════════════════════════════════════════════════════════════════════════
with tab_journal:

    journal = st.session_state.journal

    # ── Open positions ────────────────────────────────────────────────────────
    open_trades  = [t for t in journal if t.get("status") == "open"]
    closed_trades= [t for t in journal if t.get("status") == "closed"]

    # ── Summary metrics ───────────────────────────────────────────────────────
    total_invested = sum(t.get("amount_gbp", 0) for t in open_trades)
    closed_pnl     = sum(t.get("pnl_gbp", 0) for t in closed_trades
                         if t.get("pnl_gbp") is not None)
    wins  = sum(1 for t in closed_trades
                if (t.get("pnl_gbp") or 0) > 0)
    total_closed = len(closed_trades)

    c1,c2,c3,c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-num">{len(open_trades)}</div>'
            f'<div class="metric-lbl">Open trades</div></div>',
            unsafe_allow_html=True
        )
    with c2:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-num">£{total_invested:,.0f}</div>'
            f'<div class="metric-lbl">Capital deployed</div></div>',
            unsafe_allow_html=True
        )
    with c3:
        pnl_col = "#2e7d32" if closed_pnl >= 0 else "#c62828"
        pnl_sign= "+" if closed_pnl >= 0 else ""
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-num" style="color:{pnl_col}">'
            f'{pnl_sign}£{closed_pnl:,.2f}</div>'
            f'<div class="metric-lbl">Realised P&L</div></div>',
            unsafe_allow_html=True
        )
    with c4:
        wr = f"{wins}/{total_closed}" if total_closed else "—"
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-num">{wr}</div>'
            f'<div class="metric-lbl">Win / loss</div></div>',
            unsafe_allow_html=True
        )

    st.divider()

    # ── Log a new trade ───────────────────────────────────────────────────────
    st.markdown("### Log a trade")
    with st.form("new_trade", clear_on_submit=True):
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            stock = st.selectbox(
                "Stock",
                options=list(sc.EQUITY_NAMES.keys()),
                format_func=lambda x: f"{x}  —  {sc.EQUITY_NAMES[x]}"
            )
            action = st.selectbox("Action", ["BUY", "SELL"])
        with fc2:
            trade_date = st.date_input("Date", value=date.today())
            amount     = st.number_input(
                "Amount invested (£)", min_value=1.0,
                value=250.0, step=10.0
            )
        with fc3:
            price_entry = st.number_input(
                "Price per share (p or £)", min_value=0.01,
                value=1.0, step=0.01,
                help="Enter the price you paid. LSE stocks are in pence (p)."
            )
            z_entry = st.number_input(
                "Z-score at entry", value=-2.0, step=0.01,
                help="Copy the z-score from the Signals tab."
            )
        notes = st.text_input("Notes (optional)",
                              placeholder="e.g. Gold at all-time high, Fresnillo lagged")

        submitted = st.form_submit_button(
            "💾  Save trade", type="primary", width='stretch'
        )
        if submitted:
            trade = {
                "id":          len(journal) + 1,
                "stock":       stock,
                "name":        sc.EQUITY_NAMES.get(stock, stock),
                "theme":       next(
                    (p[3] for p in sc.PAIRS if p[2] == stock), ""
                ),
                "action":      action,
                "date_open":   str(trade_date),
                "amount_gbp":  round(amount, 2),
                "price_open":  round(price_entry, 4),
                "z_entry":     round(z_entry, 3),
                "notes":       notes,
                "status":      "open",
                "date_closed": None,
                "price_close": None,
                "pnl_gbp":     None,
            }
            journal.append(trade)
            st.session_state.journal = journal
            save_journal(journal)
            st.success(
                f"Saved: {action} {sc.EQUITY_NAMES.get(stock,stock)} "
                f"on {trade_date} for £{amount:,.2f}"
            )

    # ── Open trades ───────────────────────────────────────────────────────────
    if open_trades:
        st.divider()
        st.markdown("### Open positions")
        for t in reversed(open_trades):
            tag = THEME_TAG.get(t.get("theme",""), "")
            pnl_html = ""
            st.markdown(
                f'<div class="trade-open">'
                f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:4px">'
                f'<span style="font-weight:600">{t["name"]}</span>'
                f'{tag}'
                f'<span style="margin-left:auto;font-size:.8rem;color:#555">'
                f'#{t["id"]}  ·  {t["date_open"]}</span></div>'
                f'<div style="font-size:.85rem;color:#555">'
                f'Bought £{t["amount_gbp"]:,.2f} @ {t["price_open"]}  ·  '
                f'z = {t["z_entry"]:+.2f}'
                f'{f"  ·  {t[chr(110)+(chr(111)+chr(116)+chr(101)+chr(115))]}" if t.get("notes") else ""}'
                f'</div></div>',
                unsafe_allow_html=True
            )

            # Close trade button
            with st.expander(f"Close this trade — {t['name']}"):
                cc1, cc2 = st.columns(2)
                with cc1:
                    close_price = st.number_input(
                        "Closing price (p or £)",
                        min_value=0.01, value=float(t["price_open"]),
                        key=f"cp_{t['id']}"
                    )
                    close_date = st.date_input(
                        "Close date", value=date.today(),
                        key=f"cd_{t['id']}"
                    )
                with cc2:
                    # Calculate P&L
                    shares = t["amount_gbp"] / t["price_open"]
                    proceeds = shares * close_price
                    pnl = proceeds - t["amount_gbp"]
                    pnl_sign = "+" if pnl >= 0 else ""
                    pnl_colour = "#2e7d32" if pnl >= 0 else "#c62828"
                    st.markdown(
                        f'<div style="padding:12px;background:#f8f9fa;'
                        f'border-radius:8px;margin-top:4px">'
                        f'<div style="font-size:.8rem;color:#777">Estimated P&L</div>'
                        f'<div style="font-size:1.4rem;font-weight:600;color:{pnl_colour}">'
                        f'{pnl_sign}£{pnl:,.2f}</div>'
                        f'<div style="font-size:.75rem;color:#999">'
                        f'{pnl_sign}{pnl/t["amount_gbp"]*100:.1f}% return</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                if st.button(
                    f"✓  Confirm close", key=f"close_{t['id']}",
                    type="primary"
                ):
                    for tr in journal:
                        if tr["id"] == t["id"]:
                            tr["status"]      = "closed"
                            tr["date_closed"] = str(close_date)
                            tr["price_close"] = round(close_price, 4)
                            tr["pnl_gbp"]     = round(pnl, 2)
                            break
                    st.session_state.journal = journal
                    save_journal(journal)
                    st.success(
                        f"Trade closed: {pnl_sign}£{pnl:,.2f} "
                        f"({pnl_sign}{pnl/t['amount_gbp']*100:.1f}%)"
                    )
                    st.rerun()

    # ── Closed trades ─────────────────────────────────────────────────────────
    if closed_trades:
        st.divider()
        st.markdown("### Closed trades")
        for t in reversed(closed_trades):
            pnl     = t.get("pnl_gbp", 0) or 0
            pnl_sign= "+" if pnl >= 0 else ""
            pnl_col = "#2e7d32" if pnl >= 0 else "#c62828"
            tag     = THEME_TAG.get(t.get("theme",""), "")
            ret_pct = pnl/t["amount_gbp"]*100 if t["amount_gbp"] else 0
            st.markdown(
                f'<div class="trade-closed">'
                f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:4px">'
                f'<span style="font-weight:600">{t["name"]}</span>'
                f'{tag}'
                f'<span style="margin-left:auto;font-size:.85rem;font-weight:600;'
                f'color:{pnl_col}">{pnl_sign}£{pnl:,.2f} '
                f'({pnl_sign}{ret_pct:.1f}%)</span></div>'
                f'<div style="font-size:.8rem;color:#777">'
                f'{t["date_open"]} → {t.get("date_closed","?")}  ·  '
                f'£{t["amount_gbp"]:,.2f} invested  ·  '
                f'z = {t["z_entry"]:+.2f}'
                f'</div></div>',
                unsafe_allow_html=True
            )

    if not open_trades and not closed_trades:
        st.info(
            "No trades logged yet. Use the form above to record your first trade."
        )

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — HISTORY
# ═══════════════════════════════════════════════════════════════════════════════
with tab_history:
    st.markdown("### Signal history")

    hist_path = Path("signal_history.csv")
    if not hist_path.exists():
        st.info(
            "No signal history yet. History is saved automatically "
            "each time you run the scanner."
        )
    else:
        hist = pd.read_csv(hist_path)
        hist = hist.sort_values("date", ascending=False)

        col_f1, col_f2 = st.columns(2)
        with col_f1:
            action_filter = st.multiselect(
                "Filter by action",
                ["BUY","SELL","HOLD","WAIT"],
                default=["BUY","SELL"],
            )
        with col_f2:
            stock_filter = st.multiselect(
                "Filter by stock",
                sorted(hist["equity"].dropna().unique()),
            )

        filtered = hist.copy()
        if action_filter:
            filtered = filtered[filtered["action"].isin(action_filter)]
        if stock_filter:
            filtered = filtered[filtered["equity"].isin(stock_filter)]

        st.dataframe(
            filtered[["date","equity","theme","action","z","r2","reason"]]
            .rename(columns={
                "date":"Date","equity":"Ticker","theme":"Theme",
                "action":"Signal","z":"Z-score","r2":"R²","reason":"Reason"
            }),
            width='stretch',
            hide_index=True,
        )
        st.caption(f"{len(filtered)} records shown")

        # Download button
        st.download_button(
            "⬇  Download as CSV",
            data=filtered.to_csv(index=False).encode(),
            file_name=f"signal_history_{date.today()}.csv",
            mime="text/csv",
        )

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — BACKTEST
# ═══════════════════════════════════════════════════════════════════════════════
with tab_backtest:
    st.markdown("### 10-year backtest")
    st.markdown(
        "Simulates what the scanner would have done every week "
        "from your chosen start date to today, using real Yahoo Finance data."
    )

    bc1, bc2, bc3 = st.columns(3)
    with bc1:
        bt_capital = st.number_input(
            "Starting capital (£)", min_value=1000,
            max_value=100000, value=5000, step=500, key="bt_capital"
        )
    with bc2:
        bt_since = st.selectbox(
            "Start year",
            ["2015","2016","2017","2018","2019","2020"],
            index=2, key="bt_since"
        )
    with bc3:
        st.markdown("<br>", unsafe_allow_html=True)
        bt_run = st.button(
            "Run backtest", type="primary",
            use_container_width=True, key="bt_run"
        )

    st.info(
        "**Tip:** The backtest runs fastest on your laptop. "
        "Open PowerShell in your MODEL folder and run:\n"
        "`python backtest.py --capital 5000 --since 2015-01-01 --report`\n\n"
        "This opens a full HTML results page in your browser automatically."
    )

    if bt_run:
        try:
            import backtest as bt
            with st.spinner("Downloading prices and running simulation — please wait..."):
                try:
                    prices_bt = bt.fetch_prices(
                        start=f"{bt_since}-01-01", synthetic=False
                    )
                except Exception as fetch_err:
                    st.error(
                        f"Price download failed: {fetch_err}\n\n"
                        "Run locally instead: "
                        "`python backtest.py --capital 5000 --since 2015-01-01 --report`"
                    )
                    st.stop()

                nav_df, trade_df = bt.run_backtest(
                    prices_bt, capital=bt_capital
                )

            if len(trade_df) == 0:
                st.warning("No trades generated. Try an earlier start year.")
            else:
                final_nav    = nav_df["nav"].iloc[-1]
                total_ret    = (final_nav - bt_capital) / bt_capital * 100
                years        = len(nav_df) / 52
                cagr         = ((final_nav/bt_capital)**(1/years)-1)*100 if years>0 else 0
                wins         = trade_df["win"].sum()
                n_trades     = len(trade_df)
                win_rate     = wins / n_trades * 100
                max_dd       = nav_df["drawdown"].max() * 100

                m1,m2,m3,m4,m5 = st.columns(5)
                for col, val, lbl, colour in [
                    (m1, f"£{final_nav:,.0f}", "Final NAV",
                     "#2e7d32" if final_nav>bt_capital else "#c62828"),
                    (m2, f"{cagr:+.1f}%", "CAGR",
                     "#2e7d32" if cagr>0 else "#c62828"),
                    (m3, f"{win_rate:.0f}%", "Win rate", "#1565c0"),
                    (m4, f"{n_trades}", "Total trades", "#555"),
                    (m5, f"-{max_dd:.1f}%", "Max drawdown", "#c62828"),
                ]:
                    with col:
                        st.markdown(
                            f'<div class="metric-card">'
                            f'<div class="metric-num" style="color:{colour}">{val}</div>'
                            f'<div class="metric-lbl">{lbl}</div></div>',
                            unsafe_allow_html=True
                        )

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("#### Portfolio value over time")
                st.line_chart(
                    nav_df["nav"].rename("Portfolio (£)"),
                    use_container_width=True
                )

                st.markdown("#### Results by theme")
                theme_df = (
                    trade_df.groupby("theme")
                    .agg(
                        Trades=("pnl","count"),
                        Win_rate=("win","mean"),
                        Total_PnL=("pnl","sum"),
                        Avg_PnL=("pnl","mean"),
                    )
                    .sort_values("Total_PnL", ascending=False)
                )
                theme_df["Win_rate"] = theme_df["Win_rate"].map("{:.0%}".format)
                theme_df["Total_PnL"] = theme_df["Total_PnL"].map("£{:,.0f}".format)
                theme_df["Avg_PnL"]   = theme_df["Avg_PnL"].map("£{:,.0f}".format)
                st.dataframe(
                    theme_df.rename(columns={
                        "Win_rate":"Win rate",
                        "Total_PnL":"Total P&L",
                        "Avg_PnL":"Avg P&L/trade",
                    }),
                    use_container_width=True
                )

                st.markdown("#### Results by stock")
                stock_df = (
                    trade_df.groupby("name")
                    .agg(
                        Trades=("pnl","count"),
                        Win_rate=("win","mean"),
                        Total_PnL=("pnl","sum"),
                        Avg_PnL=("pnl","mean"),
                    )
                    .sort_values("Total_PnL", ascending=False)
                )
                stock_df["Win_rate"]  = stock_df["Win_rate"].map("{:.0%}".format)
                stock_df["Total_PnL"] = stock_df["Total_PnL"].map("£{:,.0f}".format)
                stock_df["Avg_PnL"]   = stock_df["Avg_PnL"].map("£{:,.0f}".format)
                st.dataframe(
                    stock_df.rename(columns={
                        "Win_rate":"Win rate",
                        "Total_PnL":"Total P&L",
                        "Avg_PnL":"Avg P&L/trade",
                    }),
                    use_container_width=True
                )

                with st.expander("Full trade log"):
                    disp = ["equity","theme","entry_date","exit_date",
                            "days_held","entry_z","exit_z","pnl","pnl_pct","win"]
                    avail = [c for c in disp if c in trade_df.columns]
                    st.dataframe(
                        trade_df[avail].sort_values("exit_date",ascending=False),
                        use_container_width=True, hide_index=True,
                    )

                col_dl1, col_dl2 = st.columns(2)
                with col_dl1:
                    st.download_button(
                        "Download trade log (CSV)",
                        data=trade_df.to_csv(index=False).encode(),
                        file_name="backtest_trades.csv", mime="text/csv",
                    )
                with col_dl2:
                    st.download_button(
                        "Download NAV history (CSV)",
                        data=nav_df.to_csv().encode(),
                        file_name="backtest_nav.csv", mime="text/csv",
                    )

                # Generate and offer HTML report download
                html = bt.generate_html_report(
                    nav_df, trade_df, bt_capital, f"{bt_since}-01-01"
                )
                st.download_button(
                    "Download full HTML report",
                    data=html.encode(),
                    file_name="backtest_report.html",
                    mime="text/html",
                )

        except ImportError:
            st.error(
                "backtest.py not found in the same folder as app.py. "
                "Make sure all four files are in your MODEL folder."
            )
        except MemoryError:
            st.error(
                "The backtest ran out of memory on the cloud server. "
                "Run it locally instead:\n"
                "`python backtest.py --capital 5000 --since 2015-01-01 --report`"
            )
        except Exception as e:
            st.error(
                f"Backtest error: {e}\n\n"
                "If this keeps happening, run locally:\n"
                "`python backtest.py --capital 5000 --since 2015-01-01 --report`"
            )

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "All stocks are LSE-listed and ISA-eligible on Trading 212. "
    "Research tool only — not financial advice. "
    "All investments can fall in value."
)
