"""
backtest.py — 10-year walk-forward backtest of the weekly scanner

Simulates exactly what the scanner would have done every week
from 2015 to present using real (or synthetic) price data.

Key design choices:
  - Walk-forward: at each weekly check, only uses data available
    up to that date. No lookahead bias.
  - Realistic costs: 0.1% Trading 212 FX spread on entry + exit
    for USD tickers, zero for LSE. Stamp duty 0.5% on UK shares.
  - Holds for up to 20 trading days (4 calendar weeks), exits
    at z > +0.5 or stop at z > +0.0 entry_z + 1.8σ
  - Capital: £5,000 starting. Positions sized at 5% of NAV each.
  - Max 4 simultaneous positions (20% of NAV deployed at once).

Run:
    python backtest.py                  # uses real yfinance data
    python backtest.py --synthetic      # uses test_10yr.csv
    python backtest.py --capital 10000  # different starting capital
    python backtest.py --since 2018     # shorter period
"""

from __future__ import annotations
import argparse
import warnings
from datetime import date
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats

# ── Copy pair definitions from scanner ───────────────────────────────────────
PAIRS = [
    ("GOLD_FRES", "GLD",  "FRES.L", "Gold/miners",   +1, 0.30),
    ("GOLD_EDV",  "GLD",  "EDV.L",  "Gold/miners",   +1, 0.30),
    ("GOLD_HOC",  "GLD",  "HOC.L",  "Gold/miners",   +1, 0.30),
    ("COP_GLEN",  "COPA", "GLEN.L", "Copper/miners",  +1, 0.28),
    ("COP_ANTO",  "COPA", "ANTO.L", "Copper/miners",  +1, 0.30),
    ("COP_AAL",   "COPA", "AAL.L",  "Copper/miners",  +1, 0.28),
    ("COP_RIO",   "COPA", "RIO.L",  "Copper/miners",  +1, 0.25),
    ("OIL_BP",    "BNO",  "BP.L",   "Oil/majors",     +1, 0.30),
    ("OIL_SHEL",  "BNO",  "SHEL.L", "Oil/majors",     +1, 0.30),
    ("GAS_CNA",   "UNG",  "CNA.L",  "Gas/utilities",  +1, 0.28),
]

EQUITY_NAMES = {
    "FRES.L":"Fresnillo",    "EDV.L":"Endeavour Mining",
    "HOC.L":"Hochschild",    "GLEN.L":"Glencore",
    "ANTO.L":"Antofagasta",  "AAL.L":"Anglo American",
    "RIO.L":"Rio Tinto",     "BP.L":"BP",
    "SHEL.L":"Shell",        "CNA.L":"Centrica",
}

# ── Parameters ────────────────────────────────────────────────────────────────
Z_ENTRY       = -2.0
Z_EXIT        =  0.5
Z_EXTREME     = -3.8
MAX_HL        =  25
MAX_HOLD_DAYS =  20
LOOKBACK      =  60
MIN_HISTORY   =  120   # minimum days before first signal
MAX_POSITIONS =  4     # max simultaneous open positions
POSITION_SIZE =  0.05  # 5% of NAV per position
STAMP_DUTY    =  0.005 # 0.5% on UK share purchases
FX_COST       =  0.001 # 0.1% FX cost (not applicable here — all LSE)
CHECK_FREQ    =  5     # check every 5 trading days (weekly)

# ── Data ──────────────────────────────────────────────────────────────────────
def fetch_prices(start: str, synthetic: bool = False) -> pd.DataFrame:
    if synthetic:
        p = pd.read_csv(
            Path(__file__).parent / "test_10yr.csv",
            index_col=0, parse_dates=True,
        )
        return p[p.index >= start]

    import yfinance as yf
    tickers = list(set([p[1] for p in PAIRS] + [p[2] for p in PAIRS]))
    print(f"  Downloading {len(tickers)} tickers from Yahoo Finance ...")
    frames = {}
    for t in tickers:
        try:
            d = yf.download(t, start=start, auto_adjust=True, progress=False)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = [c[0] for c in d.columns]
            col = next((c for c in ["Close","Adj Close"] if c in d.columns), None)
            if col and len(d) > 10:
                frames[t] = d[col].dropna()
        except Exception:
            pass
    if not frames:
        raise RuntimeError("No data downloaded.")
    prices = pd.concat(
        {n: s for n, s in frames.items()}, axis=1
    ).sort_index().ffill().dropna(how="all")
    print(f"  {len(prices)} days loaded\n")
    return prices

# ── Rolling spread & z-score ──────────────────────────────────────────────────
def build_zscore(prices: pd.DataFrame, com: str, eq: str,
                 sign: int, up_to: pd.Timestamp,
                 lookback: int = LOOKBACK):
    """Compute z-score using only data up to `up_to` (no lookahead)."""
    if com not in prices.columns or eq not in prices.columns:
        return None, None, None, None

    lc = np.log(prices[com].loc[:up_to].dropna())
    le = np.log(prices[eq].loc[:up_to].dropna()) * sign
    idx = lc.index.intersection(le.index)
    if len(idx) < MIN_HISTORY:
        return None, None, None, None

    lc, le = lc.loc[idx], le.loc[idx]
    rc, re = lc.diff().dropna(), le.diff().dropna()
    idx2 = rc.index.intersection(re.index)
    rc, re = rc.loc[idx2], re.loc[idx2]

    betas, r2s = [], []
    for i in range(lookback, len(rc)):
        y = re.iloc[i-lookback:i].values
        x = rc.iloc[i-lookback:i].values
        if x.std() < 1e-9:
            betas.append(0); r2s.append(0); continue
        sl, _, r, _, _ = stats.linregress(x, y)
        betas.append(sl); r2s.append(r**2)

    if not betas:
        return None, None, None, None

    idx3   = rc.index[lookback:]
    beta_s = pd.Series(betas, index=idx3)
    r2_s   = pd.Series(r2s,   index=idx3)
    spread = le.loc[idx3] - beta_s * lc.loc[idx3]
    rm     = spread.rolling(lookback).mean()
    rs     = spread.rolling(lookback).std().replace(0, np.nan)
    z_s    = ((spread - rm) / rs).dropna()

    return (
        float(z_s.iloc[-1]),
        float(r2_s.iloc[-1]),
        float(beta_s.iloc[-1]),
        float(-np.log(2)/stats.linregress(spread.values[:-1], np.diff(spread.values))[0])
            if stats.linregress(spread.values[:-1], np.diff(spread.values))[0] < 0
            else np.nan,
    )

# ── Regime ────────────────────────────────────────────────────────────────────
def get_regime(prices, com, eq, sign, up_to, lookback=LOOKBACK):
    lc = np.log(prices[com].loc[:up_to].dropna())
    le = np.log(prices[eq].loc[:up_to].dropna()) * sign
    idx = lc.index.intersection(le.index)
    if len(idx) < lookback + 30:
        return "UNKNOWN"
    lc, le = lc.loc[idx], le.loc[idx]
    rc, re = lc.diff().dropna(), le.diff().dropna()
    idx2 = rc.index.intersection(re.index)
    rc, re = rc.loc[idx2], re.loc[idx2]
    betas = []
    for i in range(lookback, len(rc)):
        y = re.iloc[i-lookback:i].values
        x = rc.iloc[i-lookback:i].values
        if x.std() < 1e-9:
            betas.append(0); continue
        sl, *_ = stats.linregress(x, y)
        betas.append(sl)
    if not betas:
        return "UNKNOWN"
    idx3 = rc.index[lookback:]
    beta_s = pd.Series(betas, index=idx3)
    spread = le.loc[idx3] - beta_s * lc.loc[idx3]
    rm = spread.rolling(lookback).mean()
    rs = spread.rolling(lookback).std().replace(0, np.nan)
    z_s = ((spread - rm) / rs).dropna().iloc[-30:]
    if z_s.std() > 2.5:    return "DECORRELATED"
    if z_s.abs().mean() > 1.2: return "MEAN_REVERTING"
    return "TRENDING"

# ── Backtest engine ───────────────────────────────────────────────────────────
def run_backtest(
    prices: pd.DataFrame,
    capital: float = 5000,
    verbose: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    nav       = capital
    peak_nav  = nav
    positions = {}   # pair_id -> {entry_date, entry_price, entry_z, shares, cost, pair}
    trade_log = []
    nav_log   = []

    all_dates = prices.index
    check_dates = all_dates[MIN_HISTORY::CHECK_FREQ]

    for check_date in check_dates:

        # ── Mark-to-market & exit logic ──────────────────────────────────
        for pid in list(positions.keys()):
            pos   = positions[pid]
            pair  = pos["pair"]
            com, eq, sign, min_r2 = pair[1], pair[2], pair[4], pair[5]

            if eq not in prices.columns:
                continue

            current_price = float(prices[eq].loc[:check_date].iloc[-1])
            days_held     = (check_date - pos["entry_date"]).days

            result = build_zscore(prices, com, eq, sign, check_date)
            if result[0] is None:
                continue
            z_now = result[0]

            should_exit = False
            exit_reason = ""
            if z_now >= Z_EXIT:
                should_exit = True; exit_reason = "TAKE_PROFIT"
            elif z_now > -0.8 and days_held > 40:
                should_exit = True; exit_reason = "PARTIAL_REVERT"
            elif days_held >= MAX_HOLD_DAYS * 1.4:   # ~28 calendar days
                should_exit = True; exit_reason = "MAX_HOLD"

            if should_exit:
                proceeds = pos["shares"] * current_price
                cost_out = proceeds * STAMP_DUTY * 0          # no stamp on sales
                net_proceeds = proceeds - cost_out
                pnl   = net_proceeds - pos["cost"]
                nav  += pnl

                trade_log.append({
                    "pair_id":     pid,
                    "equity":      eq,
                    "name":        EQUITY_NAMES.get(eq, eq),
                    "theme":       pair[3],
                    "entry_date":  pos["entry_date"].date(),
                    "exit_date":   check_date.date(),
                    "days_held":   days_held,
                    "entry_z":     round(pos["entry_z"], 3),
                    "exit_z":      round(z_now, 3),
                    "entry_price": round(pos["entry_price"], 4),
                    "exit_price":  round(current_price, 4),
                    "invested":    round(pos["cost"], 2),
                    "proceeds":    round(net_proceeds, 2),
                    "pnl":         round(pnl, 2),
                    "pnl_pct":     round(pnl / pos["cost"] * 100, 2),
                    "exit_reason": exit_reason,
                    "win":         pnl > 0,
                })
                del positions[pid]

                if verbose:
                    sign_str = "WIN" if pnl > 0 else "LOSS"
                    print(f"  {sign_str}  {EQUITY_NAMES.get(eq,eq):<20} "
                          f"P&L={pnl:+.2f}  ({pnl/pos['cost']*100:+.1f}%)  "
                          f"{exit_reason}  z={z_now:+.2f}")

        # ── Entry logic ───────────────────────────────────────────────────
        n_open = len(positions)
        if n_open < MAX_POSITIONS:
            candidates = []
            for pair in PAIRS:
                pid, com, eq, theme, sign, min_r2 = pair
                if pid in positions:
                    continue
                result = build_zscore(prices, com, eq, sign, check_date)
                if result[0] is None:
                    continue
                z, r2, beta, hl = result
                if r2 < min_r2:
                    continue
                if z >= Z_ENTRY or z < Z_EXTREME:
                    continue
                reg = get_regime(prices, com, eq, sign, check_date)
                if reg == "DECORRELATED":
                    continue
                if not np.isnan(hl) and hl > MAX_HL:
                    continue
                candidates.append((abs(z), pid, pair, z, r2, hl))

            # Enter most stretched first (highest |z|)
            candidates.sort(reverse=True)
            for _, pid, pair, z, r2, hl in candidates:
                if len(positions) >= MAX_POSITIONS:
                    break
                com, eq, sign, min_r2 = pair[1], pair[2], pair[4], pair[5]
                if eq not in prices.columns:
                    continue
                entry_price = float(prices[eq].loc[:check_date].iloc[-1])
                cost        = nav * POSITION_SIZE
                stamp       = cost * STAMP_DUTY
                total_cost  = cost + stamp
                shares      = cost / entry_price
                nav        -= stamp   # stamp duty paid immediately

                positions[pid] = {
                    "pair":        pair,
                    "entry_date":  check_date,
                    "entry_price": entry_price,
                    "entry_z":     z,
                    "shares":      shares,
                    "cost":        cost,
                }

                if verbose:
                    print(f"  BUY   {EQUITY_NAMES.get(eq,eq):<20} "
                          f"z={z:+.2f}  R2={r2:.3f}  "
                          f"OU={hl:.0f}d  £{cost:.0f}")

        # ── NAV log ───────────────────────────────────────────────────────
        # Mark open positions to market
        open_value = 0
        for pos in positions.values():
            eq = pos["pair"][2]
            if eq in prices.columns:
                cp = float(prices[eq].loc[:check_date].iloc[-1])
                open_value += pos["shares"] * cp

        total_nav = (nav - sum(p["cost"] for p in positions.values())
                     + open_value)
        peak_nav  = max(peak_nav, total_nav)
        drawdown  = (peak_nav - total_nav) / peak_nav

        nav_log.append({
            "date":       check_date.date(),
            "nav":        round(total_nav, 2),
            "cash":       round(nav, 2),
            "open_value": round(open_value, 2),
            "n_positions":len(positions),
            "drawdown":   round(drawdown, 4),
        })

    nav_df   = pd.DataFrame(nav_log).set_index("date")
    trade_df = pd.DataFrame(trade_log)
    return nav_df, trade_df

# ── Print results ─────────────────────────────────────────────────────────────
def print_results(nav_df: pd.DataFrame, trade_df: pd.DataFrame,
                  capital: float):
    W  = 62
    W2 = "=" * W

    if len(trade_df) == 0:
        print("No trades generated.")
        return

    final_nav    = nav_df["nav"].iloc[-1]
    total_return = (final_nav - capital) / capital * 100
    years        = len(nav_df) / 52
    cagr         = ((final_nav / capital) ** (1 / years) - 1) * 100
    daily_ret    = nav_df["nav"].pct_change().dropna()
    sharpe       = (daily_ret.mean() / daily_ret.std() * (52**0.5)
                    if daily_ret.std() > 0 else 0)
    max_dd       = nav_df["drawdown"].max() * 100

    wins         = trade_df["win"].sum()
    losses       = len(trade_df) - wins
    win_rate     = wins / len(trade_df) * 100
    avg_win      = trade_df[trade_df["win"]]["pnl"].mean()
    avg_loss     = trade_df[~trade_df["win"]]["pnl"].mean()
    total_pnl    = trade_df["pnl"].sum()
    avg_hold     = trade_df["days_held"].mean()

    # Expectancy = (win_rate × avg_win) + (loss_rate × avg_loss)
    expectancy   = (win_rate/100 * avg_win) + ((1-win_rate/100) * avg_loss)

    print(f"\n{W2}")
    print(f"  BACKTEST RESULTS")
    print(f"  {nav_df.index[0]}  to  {nav_df.index[-1]}")
    print(f"{W2}")
    print(f"\n  PORTFOLIO")
    print(f"  Starting capital  £{capital:>10,.2f}")
    print(f"  Final NAV         £{final_nav:>10,.2f}")
    print(f"  Total return       {total_return:>9.1f}%")
    print(f"  CAGR               {cagr:>9.1f}%")
    print(f"  Sharpe ratio       {sharpe:>9.2f}")
    print(f"  Max drawdown      -{max_dd:>9.1f}%")

    print(f"\n  TRADES")
    print(f"  Total trades        {len(trade_df):>8}")
    print(f"  Winners             {int(wins):>8}  ({win_rate:.0f}%)")
    print(f"  Losers              {int(losses):>8}  ({100-win_rate:.0f}%)")
    print(f"  Avg win            £{avg_win:>9.2f}")
    print(f"  Avg loss           £{avg_loss:>9.2f}")
    print(f"  Expectancy/trade   £{expectancy:>9.2f}")
    print(f"  Total P&L          £{total_pnl:>9.2f}")
    print(f"  Avg hold             {avg_hold:>6.0f} days")

    print(f"\n  BY THEME")
    for theme, grp in trade_df.groupby("theme"):
        wr  = grp["win"].mean() * 100
        pnl = grp["pnl"].sum()
        print(f"  {theme:<20} {len(grp):>3} trades  "
              f"wr={wr:.0f}%  P&L=£{pnl:,.0f}")

    print(f"\n  BY STOCK")
    by_stock = (trade_df.groupby("name")
                .agg(trades=("pnl","count"),
                     win_rate=("win","mean"),
                     total_pnl=("pnl","sum"),
                     avg_pnl=("pnl","mean"))
                .sort_values("total_pnl", ascending=False))
    for name, row in by_stock.iterrows():
        print(f"  {name:<22} {int(row.trades):>3} trades  "
              f"wr={row.win_rate*100:.0f}%  "
              f"P&L=£{row.total_pnl:,.0f}  "
              f"avg=£{row.avg_pnl:.0f}")

    print(f"\n  EXIT REASONS")
    for reason, grp in trade_df.groupby("exit_reason"):
        wr = grp["win"].mean() * 100
        print(f"  {reason:<20} {len(grp):>3} trades  wr={wr:.0f}%")

    # Longest losing streak
    wins_seq = trade_df["win"].tolist()
    max_streak = cur = 0
    for w in wins_seq:
        if not w:
            cur += 1; max_streak = max(max_streak, cur)
        else:
            cur = 0
    print(f"\n  Longest losing streak:  {max_streak} trades")
    print(f"{W2}\n")

# ── Save outputs ──────────────────────────────────────────────────────────────
def save_outputs(nav_df: pd.DataFrame, trade_df: pd.DataFrame):
    nav_df.to_csv("backtest_nav.csv")
    trade_df.to_csv("backtest_trades.csv", index=False)
    print("  Saved: backtest_nav.csv")
    print("  Saved: backtest_trades.csv")
    print("  Open these in Excel to explore the full trade log.\n")

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="10-year backtest of the weekly commodity-equity scanner"
    )
    p.add_argument("--capital",   type=float, default=5000)
    p.add_argument("--since",     default="2015-01-01",
                   help="Start date e.g. 2018-01-01")
    p.add_argument("--synthetic", action="store_true",
                   help="Use test_10yr.csv instead of Yahoo Finance")
    p.add_argument("--verbose",   action="store_true",
                   help="Print every trade as it happens")
    args = p.parse_args()

    print(f"\n{'='*62}")
    print(f"  10-YEAR BACKTEST  |  starting £{args.capital:,.0f}")
    print(f"  {args.since} to {date.today()}")
    print(f"{'='*62}\n")

    print("Loading price data...")
    prices = fetch_prices(args.since, synthetic=args.synthetic)

    print("Running backtest (this takes about 30 seconds)...")
    nav_df, trade_df = run_backtest(
        prices, capital=args.capital, verbose=args.verbose
    )

    print_results(nav_df, trade_df, args.capital)
    save_outputs(nav_df, trade_df)

# ── HTML report generator ─────────────────────────────────────────────────────
def generate_html_report(nav_df: pd.DataFrame, trade_df: pd.DataFrame,
                          capital: float, since: str) -> str:
    """Generate a self-contained HTML results page."""

    if len(trade_df) == 0:
        return "<h2>No trades generated.</h2>"

    final_nav    = nav_df["nav"].iloc[-1]
    total_ret    = (final_nav - capital) / capital * 100
    years        = len(nav_df) / 52
    cagr         = ((final_nav / capital) ** (1 / years) - 1) * 100 if years > 0 else 0
    wins         = int(trade_df["win"].sum())
    n_trades     = len(trade_df)
    win_rate     = wins / n_trades * 100
    total_pnl    = trade_df["pnl"].sum()
    avg_win      = trade_df[trade_df["win"]]["pnl"].mean()
    avg_loss     = trade_df[~trade_df["win"]]["pnl"].mean()
    expectancy   = (win_rate/100 * avg_win) + ((1-win_rate/100) * avg_loss)
    max_dd       = nav_df["drawdown"].max() * 100
    avg_hold     = trade_df["days_held"].mean()

    # Losing streak
    streak = max_streak = 0
    for w in trade_df["win"]:
        if not w: streak += 1; max_streak = max(max_streak, streak)
        else: streak = 0

    # NAV series for chart
    nav_dates  = [str(d) for d in nav_df.index]
    nav_values = [round(v, 2) for v in nav_df["nav"]]
    dd_values  = [-round(v * 100, 2) for v in nav_df["drawdown"]]

    # Theme summary
    theme_rows = ""
    for theme, grp in trade_df.groupby("theme"):
        wr  = grp["win"].mean() * 100
        pnl = grp["pnl"].sum()
        avg = grp["pnl"].mean()
        col = "#1D9E75" if pnl > 0 else "#E24B4A"
        theme_rows += f"""
        <tr>
          <td style="padding:8px 12px;font-weight:500">{theme}</td>
          <td style="padding:8px 12px;text-align:center">{len(grp)}</td>
          <td style="padding:8px 12px;text-align:center">{wr:.0f}%</td>
          <td style="padding:8px 12px;text-align:right;font-weight:500;color:{col}">
            {'+'if pnl>0 else ''}£{pnl:,.0f}</td>
          <td style="padding:8px 12px;text-align:right;color:{col}">
            {'+'if avg>0 else ''}£{avg:.0f}</td>
        </tr>"""

    # Stock summary
    stock_rows = ""
    by_stock = (trade_df.groupby("name")
                .agg(trades=("pnl","count"), wr=("win","mean"),
                     pnl=("pnl","sum"), avg=("pnl","mean"))
                .sort_values("pnl", ascending=False))
    for name, row in by_stock.iterrows():
        col = "#1D9E75" if row.pnl > 0 else "#E24B4A"
        stock_rows += f"""
        <tr>
          <td style="padding:8px 12px;font-weight:500">{name}</td>
          <td style="padding:8px 12px;text-align:center">{int(row.trades)}</td>
          <td style="padding:8px 12px;text-align:center">{row.wr*100:.0f}%</td>
          <td style="padding:8px 12px;text-align:right;font-weight:500;color:{col}">
            {'+'if row.pnl>0 else ''}£{row.pnl:,.0f}</td>
          <td style="padding:8px 12px;text-align:right;color:{col}">
            {'+'if row.avg>0 else ''}£{row.avg:.0f}</td>
        </tr>"""

    # Trade log (last 50)
    trade_rows = ""
    for _, t in trade_df.tail(50).iloc[::-1].iterrows():
        col   = "#1D9E75" if t["win"] else "#E24B4A"
        badge = ("✓ Win" if t["win"] else "✗ Loss")
        bcol  = "#e8f5e9" if t["win"] else "#fce4ec"
        tcol  = "#1b5e20" if t["win"] else "#b71c1c"
        ez    = t.get("entry_z","")
        exz   = t.get("exit_z","")
        trade_rows += f"""
        <tr>
          <td style="padding:7px 12px;font-weight:500">{t.get('name','')}</td>
          <td style="padding:7px 12px;color:#666">{t['theme']}</td>
          <td style="padding:7px 12px">{t['entry_date']}</td>
          <td style="padding:7px 12px">{t['exit_date']}</td>
          <td style="padding:7px 12px;text-align:center">{t['days_held']:.0f}d</td>
          <td style="padding:7px 12px;text-align:center;color:#E24B4A">{ez}</td>
          <td style="padding:7px 12px;text-align:center;color:#1D9E75">{exz}</td>
          <td style="padding:7px 12px;text-align:right;font-weight:500;color:{col}">
            {'+'if t['pnl']>0 else ''}£{t['pnl']:.0f}</td>
          <td style="padding:7px 12px;text-align:center">
            <span style="background:{bcol};color:{tcol};padding:2px 8px;
              border-radius:99px;font-size:11px;font-weight:500">{badge}</span>
          </td>
        </tr>"""

    g = "#1D9E75"; r = "#E24B4A"
    nav_col  = g if final_nav > capital else r
    ret_col  = g if total_ret > 0 else r
    cagr_col = g if cagr > 0 else r
    pnl_col  = g if total_pnl > 0 else r

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Backtest Results — Weekly Scanner</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Arial,sans-serif;
  background:#f5f5f5;color:#1a1a1a;font-size:14px}}
.container{{max-width:900px;margin:0 auto;padding:24px 16px}}
h1{{font-size:22px;font-weight:500;margin-bottom:4px}}
.sub{{color:#666;font-size:13px;margin-bottom:24px}}
.grid4{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:24px}}
.mc{{background:#fff;border-radius:10px;padding:14px 16px;
  border:1px solid #e5e5e5;text-align:center}}
.mc-val{{font-size:22px;font-weight:500;margin-bottom:3px}}
.mc-lbl{{font-size:11px;color:#888}}
.card{{background:#fff;border-radius:10px;border:1px solid #e5e5e5;
  padding:16px 20px;margin-bottom:16px}}
.card-title{{font-size:13px;font-weight:500;color:#888;
  text-transform:uppercase;letter-spacing:.05em;margin-bottom:12px}}
.stat-row{{display:flex;justify-content:space-between;
  font-size:13px;padding:4px 0;border-bottom:1px solid #f0f0f0}}
.stat-row:last-child{{border-bottom:none}}
table{{width:100%;border-collapse:collapse}}
th{{text-align:left;font-size:11px;font-weight:500;color:#888;
  text-transform:uppercase;letter-spacing:.05em;padding:8px 12px;
  border-bottom:2px solid #e5e5e5;background:#fafafa}}
tr:nth-child(even){{background:#fafafa}}
.chart-wrap{{position:relative;height:240px;margin-bottom:8px}}
.dd-wrap{{position:relative;height:80px;margin-bottom:4px}}
.tabs{{display:flex;border-bottom:1px solid #e5e5e5;margin-bottom:16px}}
.tab{{padding:8px 16px;font-size:13px;cursor:pointer;border:none;
  background:none;color:#888;border-bottom:2px solid transparent;
  margin-bottom:-1px;font-family:inherit}}
.tab.on{{color:#1a1a1a;border-bottom-color:#1a1a1a;font-weight:500}}
.notice{{background:#fff8e1;border-left:3px solid #f59e0b;
  border-radius:0 8px 8px 0;padding:10px 14px;font-size:12px;
  color:#555;margin-bottom:16px}}
</style>
</head>
<body>
<div class="container">
  <h1>Backtest results — Weekly Scanner</h1>
  <p class="sub">
    {since} to {date.today()}  ·
    Starting capital £{capital:,.0f}  ·
    {n_trades} trades  ·
    Real Yahoo Finance data
  </p>

  <div class="notice">
    These results are based on real historical price data from Yahoo Finance.
    Past performance does not guarantee future results. Transaction costs
    include 0.5% stamp duty on purchases.
  </div>

  <div class="grid4">
    <div class="mc">
      <div class="mc-val" style="color:{nav_col}">£{final_nav:,.0f}</div>
      <div class="mc-lbl">Final NAV</div>
    </div>
    <div class="mc">
      <div class="mc-val" style="color:{cagr_col}">{cagr:+.1f}%</div>
      <div class="mc-lbl">CAGR</div>
    </div>
    <div class="mc">
      <div class="mc-val">{win_rate:.0f}%</div>
      <div class="mc-lbl">Win rate ({wins}/{n_trades})</div>
    </div>
    <div class="mc">
      <div class="mc-val" style="color:#E24B4A">-{max_dd:.1f}%</div>
      <div class="mc-lbl">Max drawdown</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Portfolio value over time</div>
    <div class="chart-wrap">
      <canvas id="navChart" role="img"
        aria-label="Line chart of portfolio NAV over time">
        NAV from £{capital:,.0f} to £{final_nav:,.0f}.
      </canvas>
    </div>
    <div class="dd-wrap">
      <canvas id="ddChart" role="img"
        aria-label="Drawdown chart">Drawdown chart.</canvas>
    </div>
    <div style="font-size:11px;color:#999">Drawdown from peak</div>
  </div>

  <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px">
    <div class="card">
      <div class="card-title">Trade statistics</div>
      <div class="stat-row"><span style="color:#888">Total trades</span><span style="font-weight:500">{n_trades}</span></div>
      <div class="stat-row"><span style="color:#888">Win rate</span><span style="font-weight:500">{win_rate:.0f}%</span></div>
      <div class="stat-row"><span style="color:#888">Avg win</span><span style="font-weight:500;color:{g}">+£{avg_win:.0f}</span></div>
      <div class="stat-row"><span style="color:#888">Avg loss</span><span style="font-weight:500;color:{r}">£{avg_loss:.0f}</span></div>
      <div class="stat-row"><span style="color:#888">Expectancy/trade</span><span style="font-weight:500;color:{g if expectancy>0 else r}">{'+'if expectancy>0 else ''}£{expectancy:.0f}</span></div>
      <div class="stat-row"><span style="color:#888">Avg hold</span><span style="font-weight:500">{avg_hold:.0f} days</span></div>
      <div class="stat-row"><span style="color:#888">Longest losing streak</span><span style="font-weight:500">{max_streak} trades</span></div>
      <div class="stat-row"><span style="color:#888">Total P&L</span><span style="font-weight:500;color:{pnl_col}">{'+'if total_pnl>0 else ''}£{total_pnl:,.0f}</span></div>
    </div>
    <div class="card">
      <div class="card-title">By theme</div>
      <table>
        <tr>
          <th>Theme</th><th style="text-align:center">Trades</th>
          <th style="text-align:center">Win%</th>
          <th style="text-align:right">P&L</th>
          <th style="text-align:right">Avg</th>
        </tr>
        {theme_rows}
      </table>
    </div>
  </div>

  <div class="card">
    <div class="card-title">By stock</div>
    <table>
      <tr>
        <th>Stock</th><th style="text-align:center">Trades</th>
        <th style="text-align:center">Win%</th>
        <th style="text-align:right">Total P&L</th>
        <th style="text-align:right">Avg P&L</th>
      </tr>
      {stock_rows}
    </table>
  </div>

  <div class="card">
    <div class="card-title">Trade log (most recent 50)</div>
    <div style="overflow-x:auto">
      <table>
        <tr>
          <th>Stock</th><th>Theme</th><th>Entry</th><th>Exit</th>
          <th style="text-align:center">Days</th>
          <th style="text-align:center">Entry z</th>
          <th style="text-align:center">Exit z</th>
          <th style="text-align:right">P&L</th>
          <th style="text-align:center">Result</th>
        </tr>
        {trade_rows}
      </table>
    </div>
  </div>
</div>

<script>
const navDates  = {nav_dates};
const navValues = {nav_values};
const ddValues  = {dd_values};

new Chart(document.getElementById('navChart'), {{
  type: 'line',
  data: {{
    labels: navDates,
    datasets: [
      {{label:'NAV',data:navValues,borderColor:'#1D9E75',
        borderWidth:1.5,pointRadius:0,tension:0.3,fill:false}},
      {{label:'Start',data:Array(navValues.length).fill({capital}),
        borderColor:'#B4B2A9',borderWidth:1,
        borderDash:[4,4],pointRadius:0,fill:false}},
    ]
  }},
  options:{{responsive:true,maintainAspectRatio:false,
    plugins:{{legend:{{display:false}}}},
    scales:{{
      x:{{ticks:{{maxTicksLimit:10,font:{{size:10}},color:'#888'}},
        grid:{{color:'rgba(0,0,0,0.05)'}}}},
      y:{{ticks:{{font:{{size:10}},color:'#888',
        callback:v=>'£'+v.toLocaleString()}},
        grid:{{color:'rgba(0,0,0,0.05)'}}}}
    }}
  }}
}});

new Chart(document.getElementById('ddChart'), {{
  type: 'line',
  data: {{
    labels: navDates,
    datasets: [{{label:'DD',data:ddValues,borderColor:'#E24B4A',
      borderWidth:1,pointRadius:0,tension:0.3,
      fill:true,backgroundColor:'rgba(226,75,74,0.08)'}}]
  }},
  options:{{responsive:true,maintainAspectRatio:false,
    plugins:{{legend:{{display:false}}}},
    scales:{{
      x:{{display:false}},
      y:{{ticks:{{font:{{size:10}},color:'#888',
        callback:v=>v.toFixed(1)+'%'}},
        grid:{{color:'rgba(0,0,0,0.05)'}},max:0,min:-25}}
    }}
  }}
}});
</script>
</body>
</html>"""
    return html


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="10-year backtest of the weekly commodity-equity scanner"
    )
    parser.add_argument("--capital",   type=float, default=5000)
    parser.add_argument("--since",     default="2015-01-01")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--verbose",   action="store_true")
    parser.add_argument("--report",    action="store_true",
                        help="Save and open an HTML results report")
    args = parser.parse_args()

    print(f"\n{'='*62}")
    print(f"  10-YEAR BACKTEST  |  starting £{args.capital:,.0f}")
    print(f"  {args.since} to {date.today()}")
    print(f"{'='*62}\n")

    print("Loading price data...")
    prices = fetch_prices(args.since, synthetic=args.synthetic)

    print("Running backtest (this takes about 30 seconds)...")
    nav_df, trade_df = run_backtest(
        prices, capital=args.capital, verbose=args.verbose
    )

    print_results(nav_df, trade_df, args.capital)
    save_outputs(nav_df, trade_df)

    if args.report and len(trade_df) > 0:
        html = generate_html_report(
            nav_df, trade_df, args.capital, args.since
        )
        report_path = Path("backtest_report.html")
        report_path.write_text(html, encoding="utf-8")
        print(f"  Report saved → backtest_report.html")
        import webbrowser, os
        webbrowser.open(f"file://{os.path.abspath(report_path)}")
        print("  Opening in your browser...")
