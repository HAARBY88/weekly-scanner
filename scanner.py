"""
scanner.py — Weekly commodity-equity signal scanner
UK equities · Trading 212 ISA · Long-only · No shorting · No CFDs
Run: python scanner.py --capital 5000
"""
from __future__ import annotations
import argparse, json, warnings
from datetime import date
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats

# ── Universe ──────────────────────────────────────────────────────────────────
# (pair_id, commodity_ticker, equity_ticker, theme, sign, min_r2)
# sign +1 = equity moves WITH commodity (miners, oil majors, gas producers)
# sign -1 = equity moves AGAINST commodity (airlines, gas consumers)
#
# R² minimums raised to 0.30 — only trade strong relationships
PAIRS = [
    # Gold miners — strongest R² in universe, pure commodity leverage
    ("GOLD_FRES", "GLD", "FRES.L", "Gold/miners",    +1, 0.30),
    ("GOLD_EDV",  "GLD", "EDV.L",  "Gold/miners",    +1, 0.30),
    ("GOLD_HOC",  "GLD", "HOC.L",  "Gold/miners",    +1, 0.30),
    # Copper miners
    ("COP_GLEN",  "COPA", "GLEN.L", "Copper/miners",  +1, 0.28),
    ("COP_ANTO",  "COPA", "ANTO.L", "Copper/miners",  +1, 0.30),
    ("COP_AAL",   "COPA", "AAL.L",  "Copper/miners",  +1, 0.28),
    ("COP_RIO",   "COPA", "RIO.L",  "Copper/miners",  +1, 0.25),
    # Oil majors
    ("OIL_BP",    "BNO",  "BP.L",   "Oil/majors",     +1, 0.30),
    ("OIL_SHEL",  "BNO",  "SHEL.L", "Oil/majors",     +1, 0.30),
    # Gas — producer only (Centrica benefits from high gas)
    ("GAS_CNA",   "UNG",  "CNA.L",  "Gas/utilities",  +1, 0.28),
]

EQUITY_NAMES = {
    "FRES.L": "Fresnillo",
    "EDV.L":  "Endeavour Mining",
    "HOC.L":  "Hochschild Mining",
    "GLEN.L": "Glencore",
    "ANTO.L": "Antofagasta",
    "AAL.L":  "Anglo American",
    "RIO.L":  "Rio Tinto",
    "BP.L":   "BP",
    "SHEL.L": "Shell",
    "CNA.L":  "Centrica",
}

COMMODITY_NAMES = {
    "GLD":  "Gold (GLD ETF)",
    "COPA": "Copper (COPA ETF)",
    "BNO":  "Brent crude (BNO ETF)",
    "UNG":  "Natural gas (UNG ETF)",
}

# ── Thresholds ────────────────────────────────────────────────────────────────
Z_ENTRY   = -2.0   # z below this → BUY
Z_EXIT    =  0.5   # z above this → SELL (if holding)
Z_EXTREME = -3.8   # z below this → too stretched, wait
MAX_HL    =  25    # OU half-life days max
MAX_DAYS  =  20    # max hold days before forced exit
LOOKBACK  =  60    # rolling OLS window (trading days)

POSITIONS_FILE = Path(__file__).parent / "positions.json"

# ── Data fetch ────────────────────────────────────────────────────────────────
def fetch_prices(start="2018-01-01"):
    import yfinance as yf
    tickers = list(set([p[1] for p in PAIRS] + [p[2] for p in PAIRS]))
    print(f"  Downloading {len(tickers)} tickers ...")
    frames = {}
    failed = []
    for t in tickers:
        try:
            d = yf.download(t, start=start, progress=False, auto_adjust=True)
            # Flatten multi-level columns yfinance sometimes returns
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = [c[0] if isinstance(c, tuple) else c
                             for c in d.columns]
            # Pick best price column
            col = None
            for name in ["Close", "Adj Close"]:
                if name in d.columns:
                    col = name
                    break
            if col is None and len(d.columns) > 0:
                col = d.columns[0]
            if col and len(d) > 10:
                frames[t] = d[col].dropna()
            else:
                failed.append(t)
        except Exception:
            failed.append(t)

    if failed:
        print(f"  Note: no data for {', '.join(failed)} — skipping those pairs.")

    if not frames:
        raise RuntimeError(
            "No price data downloaded.\n"
            "Check your internet connection and try again in a few minutes."
        )

    # Safe DataFrame construction
    if len(frames) == 1:
        name, s = next(iter(frames.items()))
        prices = s.to_frame(name=name)
    else:
        prices = pd.concat({n: s for n, s in frames.items()}, axis=1)

    prices = prices.sort_index().ffill().dropna(how="all")
    print(f"  {len(prices)} trading days, {prices.shape[1]} tickers loaded\n")
    return prices

# ── Spread & z-score ──────────────────────────────────────────────────────────
def build_zscore(prices, com, eq, sign, lookback=LOOKBACK):
    if com not in prices.columns or eq not in prices.columns:
        return None, None, None, None
    lc = np.log(prices[com].dropna())
    le = np.log(prices[eq].dropna()) * sign
    idx = lc.index.intersection(le.index)
    lc, le = lc.loc[idx], le.loc[idx]
    rc, re = lc.diff().dropna(), le.diff().dropna()
    idx2 = rc.index.intersection(re.index)
    rc, re = rc.loc[idx2], re.loc[idx2]
    betas, r2s = [], []
    for i in range(lookback, len(rc)):
        y = re.iloc[i - lookback:i].values
        x = rc.iloc[i - lookback:i].values
        if x.std() < 1e-9:
            betas.append(0); r2s.append(0); continue
        sl, _, r, _, _ = stats.linregress(x, y)
        betas.append(sl); r2s.append(r ** 2)
    if not betas:
        return None, None, None, None
    idx3   = rc.index[lookback:]
    beta_s = pd.Series(betas, index=idx3)
    r2_s   = pd.Series(r2s,   index=idx3)
    spread = le.loc[idx3] - beta_s * lc.loc[idx3]
    rm     = spread.rolling(lookback).mean()
    rs     = spread.rolling(lookback).std().replace(0, np.nan)
    return ((spread - rm) / rs).dropna(), beta_s, r2_s, spread

# ── OU half-life ──────────────────────────────────────────────────────────────
def halflife(spread):
    s = spread.dropna().iloc[-60:].values
    if len(s) < 20:
        return np.nan
    sl, sd = s[:-1], np.diff(s)
    if sl.std() < 1e-9:
        return np.nan
    slope, *_ = stats.linregress(sl, sd)
    return round(-np.log(2) / slope, 1) if slope < 0 else np.nan

# ── Regime ────────────────────────────────────────────────────────────────────
def regime(z_s):
    if len(z_s) < 30:
        return "UNKNOWN"
    r = z_s.iloc[-30:]
    if r.std() > 2.5:
        return "DECORRELATED"
    if r.abs().mean() > 1.2:
        return "MEAN_REVERTING"
    return "TRENDING"

# ── Position memory ───────────────────────────────────────────────────────────
def load_positions():
    return (json.loads(POSITIONS_FILE.read_text())
            if POSITIONS_FILE.exists() else {})

def save_positions(pos):
    POSITIONS_FILE.write_text(json.dumps(pos, indent=2))

# ── Signal logic ──────────────────────────────────────────────────────────────
def compute_signal(pair_id, z, r2, reg, hl, min_r2, positions):
    held = pair_id in positions
    if held:
        pos  = positions[pair_id]
        ez   = pos.get("entry_z", -99)
        days = pos.get("days_held", 0)
        if z >= Z_EXIT:
            return "SELL", f"Spread closed (z={z:+.2f}). Take profit."
        if z > -0.8 and days > 8:
            return "SELL", f"Mostly closed after {days}d. Clean exit."
        if days >= MAX_DAYS:
            return "SELL", f"20-day max hold reached. Exit now."
        if reg == "DECORRELATED":
            return "SELL", "Relationship broken down. Exit to protect capital."
        return "HOLD", (
            f"Still stretched (z={z:+.2f}). "
            f"Entered z={ez:+.2f}, {days}d ago. Keep holding."
        )
    # Entry checks
    if r2 < min_r2:
        return "WAIT", (
            f"R2={r2:.3f} below {min_r2} minimum — "
            f"commodity relationship too weak to trade right now"
        )
    if reg == "DECORRELATED":
        return "WAIT", "DECORRELATED regime — commodity link has broken down"
    if not np.isnan(hl) and hl > MAX_HL:
        return "WAIT", (
            f"OU half-life {hl:.0f}d > {MAX_HL}d max — "
            f"spread reverts too slowly for 20d hold"
        )
    if z < Z_EXTREME:
        return "WAIT", (
            f"z={z:+.2f} is extreme (below -3.8). "
            f"Wait for spread to stabilise before entering."
        )
    if z < Z_ENTRY:
        return "BUY", (
            f"Stock cheap vs commodity (z={z:+.2f}). "
            f"R2={r2:.3f}, OU half-life={hl:.0f}d, regime={reg}."
        )
    return "WAIT", f"z={z:+.2f} — within normal range. Nothing to do this week."

# ── Trading 212 instructions ──────────────────────────────────────────────────
def t212(action, equity, capital, z):
    name = EQUITY_NAMES.get(equity, equity)
    pct  = min(0.06 * (1 + abs(z) * 0.15), 0.12)
    amt  = int(round(capital * pct, -1))
    if action == "BUY":
        return (
            f"  Trading 212 ISA:\n"
            f"  1. Search '{equity}' > select {name} (LSE)\n"
            f"  2. Tap BUY > enter GBP{amt:,} "
            f"({pct*100:.0f}% of capital)\n"
            f"  3. Order type: Market > Confirm\n"
            f"  4. Note entry z-score ({z:+.2f}) and today's date\n"
        )
    if action == "SELL":
        return (
            f"  Trading 212 ISA:\n"
            f"  1. Portfolio > find {name}\n"
            f"  2. Tap holding > Sell > All shares > Confirm\n"
        )
    return ""

# ── Main runner ───────────────────────────────────────────────────────────────
def run(capital=5000, dry_run=False, show_all=False,
        prices_override=None):

    today = date.today().isoformat()
    W = 60
    print(f"\n{'='*W}")
    print(f"  WEEKLY SCANNER  |  {today}")
    print(f"  10 UK stocks  |  Trading 212 ISA  |  Long-only")
    print(f"{'='*W}\n")

    prices = (prices_override if prices_override is not None
              else fetch_prices())

    positions = load_positions()
    for pid in positions:
        positions[pid]["days_held"] = (
            positions[pid].get("days_held", 0) + 1
        )

    results = []
    for pair_id, com, eq, theme, sign, min_r2 in PAIRS:
        z_s, beta_s, r2_s, spread_s = build_zscore(
            prices, com, eq, sign
        )
        if z_s is None or len(z_s) < 5:
            results.append(dict(
                pair_id=pair_id, equity=eq, theme=theme,
                action="WAIT", reason="Insufficient data",
                z=None, r2=None, hl=None, reg=None, beta=None,
            ))
            continue

        z_val    = float(z_s.iloc[-1])
        r2_val   = float(r2_s.iloc[-1])
        beta_val = float(beta_s.iloc[-1])
        hl_val   = halflife(spread_s)
        reg_val  = regime(z_s)

        act, rsn = compute_signal(
            pair_id, z_val, r2_val, reg_val,
            hl_val, min_r2, positions
        )
        results.append(dict(
            pair_id=pair_id, equity=eq, theme=theme,
            action=act, reason=rsn,
            z=round(z_val, 2),
            r2=round(r2_val, 3),
            hl=round(hl_val, 1) if not np.isnan(hl_val) else None,
            reg=reg_val,
            beta=round(beta_val, 3),
        ))

        if not dry_run:
            if act == "BUY":
                positions[pair_id] = dict(
                    equity=eq,
                    entry_z=round(z_val, 2),
                    entry_date=today,
                    days_held=0,
                )
            elif act == "SELL":
                positions.pop(pair_id, None)

    if not dry_run:
        save_positions(positions)

    # Sort: BUY/SELL first, then HOLD, then WAIT
    ORDER = {"BUY": 0, "SELL": 1, "HOLD": 2, "WAIT": 3}
    results.sort(key=lambda x: (
        ORDER[x["action"]],
        -(abs(x["z"]) if x["z"] is not None else 0)
    ))

    buys  = [r for r in results if r["action"] == "BUY"]
    sells = [r for r in results if r["action"] == "SELL"]
    holds = [r for r in results if r["action"] == "HOLD"]
    waits = [r for r in results if r["action"] == "WAIT"]

    ICON = {"BUY": ">>>", "SELL": ">>>", "HOLD": "   ", "WAIT": "   "}

    def print_r(r, impl=False):
        name = EQUITY_NAMES.get(r["equity"], r["equity"])
        zs   = f"z={r['z']:+.2f}" if r["z"] is not None else ""
        r2s  = f"R2={r['r2']:.3f}" if r["r2"] is not None else ""
        hls  = f"OU={r['hl']}d"    if r["hl"] else ""
        icon = ICON[r["action"]]
        print(f"  {icon} {r['action']:<4}  {name:<22}  [{r['theme']}]")
        print(f"         {r['reason']}")
        if zs:
            print(f"         {zs}  {r2s}  {hls}  {r['reg'] or ''}")
        if impl and r["action"] in ("BUY", "SELL"):
            print()
            print(t212(r["action"], r["equity"],
                       capital, r["z"] or 0))

    def section(title, items, impl=False):
        if not items:
            return
        print(f"{'─'*W}")
        print(f"  {title}\n")
        for r in items:
            print_r(r, impl=impl)
            print()

    section("ACTION REQUIRED — do these today",
            buys + sells, impl=True)
    section("HOLDING — check again mid-week", holds)

    if show_all or not (buys or sells or holds):
        section("WATCHING — no action yet", waits)
    elif waits:
        print(f"{'─'*W}")
        print(f"  WATCHING  "
              f"({len(waits)} pairs — run with --full to see all)\n")
        for r in waits:
            name = EQUITY_NAMES.get(r["equity"], r["equity"])
            zs   = f"z={r['z']:+.2f}" if r["z"] else "n/a"
            print(f"  .  {name:<24}  {zs}  "
                  f"{r['reason'][:48]}")
        print()

    deployed = len(positions)
    print(f"{'='*W}")
    print(f"  {len(buys)} BUY  .  {len(sells)} SELL  "
          f".  {len(holds)} HOLD  .  {len(waits)} WAIT")
    print(f"  Capital GBP{int(capital):,}  .  "
          f"Positions open: {deployed}")
    if positions:
        names = [
            EQUITY_NAMES.get(v["equity"], v["equity"])
            for v in positions.values()
        ]
        print(f"  Holding: {', '.join(names)}")
    print(f"{'='*W}\n")

    # Save outputs
    if not dry_run:
        out = dict(date=today, capital=capital,
                   positions=positions, signals=results)
        (Path(__file__).parent / "signals_latest.json").write_text(
            json.dumps(out, indent=2, default=str)
        )
        hist = Path(__file__).parent / "signal_history.csv"
        df = pd.DataFrame([
            dict(date=today, **{k: v for k, v in r.items()})
            for r in results
        ])
        df.to_csv(hist, mode="a",
                  header=not hist.exists(), index=False)

    return results

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Weekly UK commodity-equity scanner "
                    "for Trading 212 ISA"
    )
    p.add_argument("--capital", type=float, default=5000,
                   help="Your capital in GBP (default: 5000)")
    p.add_argument("--dry-run", action="store_true",
                   help="Print signals only, save nothing")
    p.add_argument("--full",    action="store_true",
                   help="Show all pairs including WAITs")
    p.add_argument("--reset",   action="store_true",
                   help="Clear position memory and start fresh")
    args = p.parse_args()

    if args.reset and POSITIONS_FILE.exists():
        POSITIONS_FILE.unlink()
        print("  Position memory cleared.\n")

    run(capital=args.capital,
        dry_run=args.dry_run,
        show_all=args.full)
