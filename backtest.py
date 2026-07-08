"""
backtest.py - 10-year walk-forward backtest of the weekly scanner
Run: python backtest.py --capital 5000 --since 2015-01-01 --report
"""
from __future__ import annotations
import argparse, warnings
from datetime import date
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats

PAIRS = [
    ("GOLD_FRES","GLD","FRES.L","Gold/miners",1,0.30),
    ("GOLD_EDV","GLD","EDV.L","Gold/miners",1,0.30),
    ("GOLD_HOC","GLD","HOC.L","Gold/miners",1,0.30),
    ("COP_GLEN","COPA","GLEN.L","Copper/miners",1,0.28),
    ("COP_ANTO","COPA","ANTO.L","Copper/miners",1,0.30),
    ("COP_AAL","COPA","AAL.L","Copper/miners",1,0.28),
    ("COP_RIO","COPA","RIO.L","Copper/miners",1,0.25),
    ("OIL_BP","BNO","BP.L","Oil/majors",1,0.30),
    ("OIL_SHEL","BNO","SHEL.L","Oil/majors",1,0.30),
    ("GAS_CNA","UNG","CNA.L","Gas/utilities",1,0.28),
]
EQUITY_NAMES = {
    "FRES.L":"Fresnillo","EDV.L":"Endeavour Mining","HOC.L":"Hochschild",
    "GLEN.L":"Glencore","ANTO.L":"Antofagasta","AAL.L":"Anglo American",
    "RIO.L":"Rio Tinto","BP.L":"BP","SHEL.L":"Shell","CNA.L":"Centrica",
}
Z_ENTRY=(-2.0); Z_EXIT=(0.5); Z_EXTREME=(-3.8)
MAX_HL=25; MAX_HOLD_DAYS=20; LOOKBACK=60; MIN_HISTORY=120
MAX_POSITIONS=4; POSITION_SIZE=0.05; STAMP_DUTY=0.005; CHECK_FREQ=5

def fetch_prices(start, synthetic=False):
    if synthetic:
        p = pd.read_csv(Path(__file__).parent/"test_10yr.csv",index_col=0,parse_dates=True)
        return p[p.index >= start]
    import yfinance as yf
    tickers = list(set([p[1] for p in PAIRS]+[p[2] for p in PAIRS]))
    print(f"  Downloading {len(tickers)} tickers from Yahoo Finance...")
    frames={}
    for t in tickers:
        try:
            d = yf.download(t,start=start,auto_adjust=True,progress=False)
            if isinstance(d.columns,pd.MultiIndex):
                d.columns=[c[0] for c in d.columns]
            col=next((c for c in ["Close","Adj Close"] if c in d.columns),None)
            if col and len(d)>10:
                frames[t]=d[col].dropna()
        except Exception:
            pass
    if not frames:
        raise RuntimeError("No data downloaded. Check internet connection.")
    prices=pd.concat({n:s for n,s in frames.items()},axis=1).sort_index().ffill().dropna(how="all")
    print(f"  {len(prices)} days loaded\n")
    return prices

def build_zscore(prices, com, eq, sign, up_to, lookback=LOOKBACK):
    try:
        if com not in prices.columns or eq not in prices.columns:
            return None,None,None,None
        com_s=prices[com].loc[:up_to].dropna()
        eq_s=prices[eq].loc[:up_to].dropna()
        if len(com_s)<MIN_HISTORY or len(eq_s)<MIN_HISTORY:
            return None,None,None,None
        lc=np.log(com_s); le=np.log(eq_s)*sign
        idx=lc.index.intersection(le.index)
        if len(idx)<MIN_HISTORY:
            return None,None,None,None
        lc,le=lc.loc[idx],le.loc[idx]
        rc,re=lc.diff().dropna(),le.diff().dropna()
        idx2=rc.index.intersection(re.index)
        rc,re=rc.loc[idx2],re.loc[idx2]
        if len(rc)<lookback+10:
            return None,None,None,None
        betas,r2s=[],[]
        for i in range(lookback,len(rc)):
            y=re.iloc[i-lookback:i].values; x=rc.iloc[i-lookback:i].values
            if x.std()<1e-9: betas.append(0);r2s.append(0);continue
            sl,_,r,_,_=stats.linregress(x,y); betas.append(sl);r2s.append(r**2)
        if not betas: return None,None,None,None
        idx3=rc.index[lookback:]
        if len(idx3)!=len(betas): return None,None,None,None
        beta_s=pd.Series(betas,index=idx3); r2_s=pd.Series(r2s,index=idx3)
        spread=le.loc[idx3]-beta_s*lc.loc[idx3]
        rm=spread.rolling(lookback).mean()
        rs=spread.rolling(lookback).std().replace(0,np.nan)
        z_s=((spread-rm)/rs).dropna()
        if len(z_s)==0: return None,None,None,None
        sv=spread.values
        slope,*_=stats.linregress(sv[:-1],np.diff(sv)) if len(sv)>2 else (0,)
        hl=float(-np.log(2)/slope) if slope<0 else np.nan
        return float(z_s.iloc[-1]),float(r2_s.iloc[-1]),float(beta_s.iloc[-1]),hl
    except Exception:
        return None,None,None,None

def get_regime(prices, com, eq, sign, up_to, lookback=LOOKBACK):
    try:
        if com not in prices.columns or eq not in prices.columns:
            return "UNKNOWN"
        com_s=prices[com].loc[:up_to].dropna()
        eq_s=prices[eq].loc[:up_to].dropna()
        if len(com_s)<lookback+30 or len(eq_s)<lookback+30:
            return "UNKNOWN"
        lc=np.log(com_s); le=np.log(eq_s)*sign
        idx=lc.index.intersection(le.index)
        if len(idx)<lookback+30: return "UNKNOWN"
        lc,le=lc.loc[idx],le.loc[idx]
        rc,re=lc.diff().dropna(),le.diff().dropna()
        idx2=rc.index.intersection(re.index)
        rc,re=rc.loc[idx2],re.loc[idx2]
        betas=[]
        for i in range(lookback,len(rc)):
            y=re.iloc[i-lookback:i].values; x=rc.iloc[i-lookback:i].values
            if x.std()<1e-9: betas.append(0);continue
            sl,*_=stats.linregress(x,y); betas.append(sl)
        if not betas: return "UNKNOWN"
        idx3=rc.index[lookback:]
        if len(idx3)!=len(betas): return "UNKNOWN"
        beta_s=pd.Series(betas,index=idx3)
        spread=le.loc[idx3]-beta_s*lc.loc[idx3]
        rm=spread.rolling(lookback).mean()
        rs=spread.rolling(lookback).std().replace(0,np.nan)
        z_s=((spread-rm)/rs).dropna()
        if len(z_s)<30: return "UNKNOWN"
        z_s=z_s.iloc[-30:]
        if z_s.std()>2.5: return "DECORRELATED"
        if z_s.abs().mean()>1.2: return "MEAN_REVERTING"
        return "TRENDING"
    except Exception:
        return "UNKNOWN"

def safe_price(prices, eq, up_to):
    try:
        s=prices[eq].loc[:up_to].dropna()
        return float(s.iloc[-1]) if len(s)>0 else None
    except Exception:
        return None

def run_backtest(prices, capital=5000, verbose=False):
    nav=capital; peak_nav=nav
    positions={}; trade_log=[]; nav_log=[]
    all_dates=prices.index
    check_dates=all_dates[MIN_HISTORY::CHECK_FREQ]

    for check_date in check_dates:
        # Mark-to-market and exits
        for pid in list(positions.keys()):
            pos=positions[pid]; pair=pos["pair"]
            com,eq,sign,min_r2=pair[1],pair[2],pair[4],pair[5]
            cp=safe_price(prices,eq,check_date)
            if cp is None: continue
            days_held=(check_date-pos["entry_date"]).days
            result=build_zscore(prices,com,eq,sign,check_date)
            if result[0] is None: continue
            z_now=result[0]
            should_exit=False; exit_reason=""
            if z_now>=Z_EXIT: should_exit=True;exit_reason="TAKE_PROFIT"
            elif z_now>-0.8 and days_held>40: should_exit=True;exit_reason="PARTIAL_REVERT"
            elif days_held>=MAX_HOLD_DAYS*1.4: should_exit=True;exit_reason="MAX_HOLD"
            if should_exit:
                proceeds=pos["shares"]*cp; pnl=proceeds-pos["cost"]; nav+=pnl
                trade_log.append({
                    "pair_id":pid,"equity":eq,"name":EQUITY_NAMES.get(eq,eq),
                    "theme":pair[3],"entry_date":pos["entry_date"].date(),
                    "exit_date":check_date.date(),"days_held":days_held,
                    "entry_z":round(pos["entry_z"],3),"exit_z":round(z_now,3),
                    "entry_price":round(pos["entry_price"],4),"exit_price":round(cp,4),
                    "invested":round(pos["cost"],2),"proceeds":round(proceeds,2),
                    "pnl":round(pnl,2),"pnl_pct":round(pnl/pos["cost"]*100,2),
                    "exit_reason":exit_reason,"win":pnl>0,
                })
                del positions[pid]
                if verbose:
                    print(f"  {'WIN' if pnl>0 else 'LOSS'}  {EQUITY_NAMES.get(eq,eq):<20} P&L={pnl:+.0f}  z={z_now:+.2f}")

        # Entries
        if len(positions)<MAX_POSITIONS:
            candidates=[]
            for pair in PAIRS:
                pid,com,eq,theme,sign,min_r2=pair
                if pid in positions: continue
                result=build_zscore(prices,com,eq,sign,check_date)
                if result[0] is None: continue
                z,r2,beta,hl=result
                if r2<min_r2 or z>=Z_ENTRY or z<Z_EXTREME: continue
                reg=get_regime(prices,com,eq,sign,check_date)
                if reg=="DECORRELATED": continue
                if not np.isnan(hl) and hl>MAX_HL: continue
                candidates.append((abs(z),pid,pair,z,r2,hl))
            candidates.sort(reverse=True)
            for _,pid,pair,z,r2,hl in candidates:
                if len(positions)>=MAX_POSITIONS: break
                eq=pair[2]
                ep=safe_price(prices,eq,check_date)
                if ep is None: continue
                cost=nav*POSITION_SIZE; stamp=cost*STAMP_DUTY; nav-=stamp
                positions[pid]={
                    "pair":pair,"entry_date":check_date,
                    "entry_price":ep,"entry_z":z,
                    "shares":cost/ep,"cost":cost,
                }
                if verbose:
                    print(f"  BUY   {EQUITY_NAMES.get(eq,eq):<20} z={z:+.2f}  R2={r2:.3f}  OU={hl:.0f}d  £{cost:.0f}")

        # NAV log
        open_value=sum(
            pos["shares"]*safe_price(prices,pos["pair"][2],check_date)
            for pos in positions.values()
            if safe_price(prices,pos["pair"][2],check_date) is not None
        )
        total_nav=nav-sum(p["cost"] for p in positions.values())+open_value
        peak_nav=max(peak_nav,total_nav)
        drawdown=(peak_nav-total_nav)/peak_nav if peak_nav>0 else 0
        nav_log.append({
            "date":check_date.date(),"nav":round(total_nav,2),
            "n_positions":len(positions),"drawdown":round(drawdown,4),
        })

    nav_df=pd.DataFrame(nav_log).set_index("date")
    trade_df=pd.DataFrame(trade_log)
    return nav_df, trade_df

def print_results(nav_df, trade_df, capital):
    W="="*62
    if len(trade_df)==0:
        print("No trades generated."); return
    final_nav=nav_df["nav"].iloc[-1]; years=len(nav_df)/52
    total_ret=(final_nav-capital)/capital*100
    cagr=((final_nav/capital)**(1/years)-1)*100 if years>0 else 0
    daily_ret=nav_df["nav"].pct_change().dropna()
    sharpe=daily_ret.mean()/daily_ret.std()*(52**0.5) if daily_ret.std()>0 else 0
    max_dd=nav_df["drawdown"].max()*100
    wins=int(trade_df["win"].sum()); n=len(trade_df); wr=wins/n*100
    avg_win=trade_df[trade_df["win"]]["pnl"].mean()
    avg_loss=trade_df[~trade_df["win"]]["pnl"].mean()
    expectancy=(wr/100*avg_win)+((1-wr/100)*avg_loss)
    streak=ms=0
    for w in trade_df["win"]:
        if not w: streak+=1;ms=max(ms,streak)
        else: streak=0
    print(f"\n{W}\n  BACKTEST RESULTS  |  {nav_df.index[0]} to {nav_df.index[-1]}\n{W}")
    print(f"\n  Starting capital  £{capital:>10,.2f}")
    print(f"  Final NAV         £{final_nav:>10,.2f}")
    print(f"  Total return       {total_ret:>9.1f}%")
    print(f"  CAGR               {cagr:>9.1f}%")
    print(f"  Sharpe ratio       {sharpe:>9.2f}")
    print(f"  Max drawdown      -{max_dd:>9.1f}%")
    print(f"\n  Total trades        {n:>8}")
    print(f"  Win rate            {wr:>8.0f}%")
    print(f"  Avg win            £{avg_win:>9.2f}")
    print(f"  Avg loss           £{avg_loss:>9.2f}")
    print(f"  Expectancy/trade   £{expectancy:>9.2f}")
    print(f"  Longest losing streak: {ms} trades")
    print(f"\n  By theme:")
    for theme,g in trade_df.groupby("theme"):
        wr_t=g["win"].mean()*100
        print(f"    {theme:<20} {len(g):>3} trades  wr={wr_t:.0f}%  P&L=£{g['pnl'].sum():,.0f}")
    print(f"\n  By stock:")
    bs=(trade_df.groupby("name").agg(trades=("pnl","count"),wr=("win","mean"),
        pnl=("pnl","sum"),avg=("pnl","mean")).sort_values("pnl",ascending=False))
    for name,row in bs.iterrows():
        print(f"    {name:<22} {int(row.trades):>3}tr  wr={row.wr*100:.0f}%  P&L=£{row.pnl:,.0f}  avg=£{row.avg:.0f}")
    print(f"\n{W}\n")

def generate_html_report(nav_df, trade_df, capital, since):
    if len(trade_df)==0: return "<h2>No trades generated.</h2>"
    final_nav=nav_df["nav"].iloc[-1]; years=len(nav_df)/52
    total_ret=(final_nav-capital)/capital*100
    cagr=((final_nav/capital)**(1/years)-1)*100 if years>0 else 0
    wins=int(trade_df["win"].sum()); n=len(trade_df); wr=wins/n*100
    avg_win=trade_df[trade_df["win"]]["pnl"].mean()
    avg_loss=trade_df[~trade_df["win"]]["pnl"].mean()
    expectancy=(wr/100*avg_win)+((1-wr/100)*avg_loss)
    max_dd=nav_df["drawdown"].max()*100
    avg_hold=trade_df["days_held"].mean()
    streak=ms=0
    for w in trade_df["win"]:
        if not w: streak+=1;ms=max(ms,streak)
        else: streak=0
    nav_dates=str([str(d) for d in nav_df.index])
    nav_vals=str([round(v,2) for v in nav_df["nav"]])
    dd_vals=str([-round(v*100,2) for v in nav_df["drawdown"]])
    g="#1D9E75"; r="#E24B4A"
    nc=g if final_nav>capital else r; cc=g if cagr>0 else r; pc=g if expectancy>0 else r

    theme_rows=""
    for theme,grp in trade_df.groupby("theme"):
        wr_t=grp["win"].mean()*100; pnl=grp["pnl"].sum(); avg=grp["pnl"].mean()
        col=g if pnl>0 else r
        theme_rows+=f"<tr><td>{theme}</td><td style='text-align:center'>{len(grp)}</td><td style='text-align:center'>{wr_t:.0f}%</td><td style='text-align:right;color:{col};font-weight:500'>{'+'if pnl>0 else''}£{pnl:,.0f}</td><td style='text-align:right;color:{col}'>{'+'if avg>0 else''}£{avg:.0f}</td></tr>"

    stock_rows=""
    bs=(trade_df.groupby("name").agg(trades=("pnl","count"),wr=("win","mean"),
        pnl=("pnl","sum"),avg=("pnl","mean")).sort_values("pnl",ascending=False))
    for name,row in bs.iterrows():
        col=g if row.pnl>0 else r
        stock_rows+=f"<tr><td style='font-weight:500'>{name}</td><td style='text-align:center'>{int(row.trades)}</td><td style='text-align:center'>{row.wr*100:.0f}%</td><td style='text-align:right;color:{col};font-weight:500'>{'+'if row.pnl>0 else''}£{row.pnl:,.0f}</td><td style='text-align:right;color:{col}'>{'+'if row.avg>0 else''}£{row.avg:.0f}</td></tr>"

    trade_rows=""
    for _,t in trade_df.tail(50).iloc[::-1].iterrows():
        col=g if t["win"] else r
        bc="#e8f5e9" if t["win"] else "#fce4ec"; tc="#1b5e20" if t["win"] else "#b71c1c"
        trade_rows+=f"<tr><td style='font-weight:500'>{t.get('name','')}</td><td style='color:#666'>{t['theme']}</td><td>{t['entry_date']}</td><td>{t['exit_date']}</td><td style='text-align:center'>{t['days_held']:.0f}d</td><td style='text-align:center;color:#E24B4A'>{t.get('entry_z','')}</td><td style='text-align:center;color:#1D9E75'>{t.get('exit_z','')}</td><td style='text-align:right;color:{col};font-weight:500'>{'+'if t['pnl']>0 else''}£{t['pnl']:.0f}</td><td style='text-align:center'><span style='background:{bc};color:{tc};padding:2px 8px;border-radius:99px;font-size:11px;font-weight:500'>{'Win'if t['win'] else'Loss'}</span></td></tr>"

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>Backtest Results</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<style>*{{box-sizing:border-box;margin:0;padding:0}}body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Arial,sans-serif;background:#f5f5f5;color:#1a1a1a;font-size:14px}}.wrap{{max-width:920px;margin:0 auto;padding:24px 16px}}h1{{font-size:22px;font-weight:500;margin-bottom:4px}}.sub{{color:#666;font-size:13px;margin-bottom:20px}}.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:20px}}.mc{{background:#fff;border-radius:10px;padding:14px;border:1px solid #e5e5e5;text-align:center}}.mv{{font-size:22px;font-weight:500;margin-bottom:3px}}.ml{{font-size:11px;color:#888}}.card{{background:#fff;border-radius:10px;border:1px solid #e5e5e5;padding:16px 20px;margin-bottom:16px}}.ct{{font-size:12px;font-weight:500;color:#888;text-transform:uppercase;letter-spacing:.05em;margin-bottom:12px}}.sr{{display:flex;justify-content:space-between;font-size:13px;padding:4px 0;border-bottom:1px solid #f0f0f0}}.sr:last-child{{border:none}}table{{width:100%;border-collapse:collapse}}th{{text-align:left;font-size:11px;font-weight:500;color:#888;text-transform:uppercase;padding:8px 10px;border-bottom:2px solid #e5e5e5;background:#fafafa}}td{{padding:7px 10px}}tr:nth-child(even){{background:#fafafa}}.g2{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px}}.notice{{background:#fff8e1;border-left:3px solid #f59e0b;border-radius:0 8px 8px 0;padding:10px 14px;font-size:12px;color:#555;margin-bottom:16px}}</style>
</head><body><div class="wrap">
<h1>Backtest results — Weekly Scanner</h1>
<p class="sub">{since} to {date.today()} · Starting capital £{capital:,.0f} · {n} trades · Real Yahoo Finance data</p>
<div class="notice">Based on real historical price data. Past performance does not guarantee future results. Includes 0.5% stamp duty on purchases.</div>
<div class="grid">
<div class="mc"><div class="mv" style="color:{nc}">£{final_nav:,.0f}</div><div class="ml">Final NAV</div></div>
<div class="mc"><div class="mv" style="color:{cc}">{cagr:+.1f}%</div><div class="ml">CAGR</div></div>
<div class="mc"><div class="mv">{wr:.0f}%</div><div class="ml">Win rate ({wins}/{n})</div></div>
<div class="mc"><div class="mv" style="color:{r}">-{max_dd:.1f}%</div><div class="ml">Max drawdown</div></div>
</div>
<div class="card"><div class="ct">Portfolio value over time</div>
<div style="position:relative;height:240px;margin-bottom:8px"><canvas id="nc" role="img" aria-label="NAV chart">NAV from £{capital:,.0f} to £{final_nav:,.0f}</canvas></div>
<div style="position:relative;height:80px"><canvas id="dc" role="img" aria-label="Drawdown">Drawdown chart</canvas></div>
<div style="font-size:11px;color:#999;margin-top:4px">Drawdown from peak</div></div>
<div class="g2">
<div class="card"><div class="ct">Trade statistics</div>
<div class="sr"><span style="color:#888">Total trades</span><span style="font-weight:500">{n}</span></div>
<div class="sr"><span style="color:#888">Win rate</span><span style="font-weight:500">{wr:.0f}%</span></div>
<div class="sr"><span style="color:#888">Avg win</span><span style="font-weight:500;color:{g}">+£{avg_win:.0f}</span></div>
<div class="sr"><span style="color:#888">Avg loss</span><span style="font-weight:500;color:{r}">£{avg_loss:.0f}</span></div>
<div class="sr"><span style="color:#888">Expectancy/trade</span><span style="font-weight:500;color:{pc}">{'+'if expectancy>0 else''}£{expectancy:.0f}</span></div>
<div class="sr"><span style="color:#888">Avg hold</span><span style="font-weight:500">{avg_hold:.0f} days</span></div>
<div class="sr"><span style="color:#888">Longest losing streak</span><span style="font-weight:500">{ms} trades</span></div>
<div class="sr"><span style="color:#888">Total P&L</span><span style="font-weight:500;color:{g if (final_nav-capital)>0 else r}">{'+'if(final_nav-capital)>0 else''}£{final_nav-capital:,.0f}</span></div>
</div>
<div class="card"><div class="ct">By theme</div>
<table><tr><th>Theme</th><th style="text-align:center">Trades</th><th style="text-align:center">Win%</th><th style="text-align:right">P&L</th><th style="text-align:right">Avg</th></tr>{theme_rows}</table>
</div></div>
<div class="card"><div class="ct">By stock</div>
<table><tr><th>Stock</th><th style="text-align:center">Trades</th><th style="text-align:center">Win%</th><th style="text-align:right">Total P&L</th><th style="text-align:right">Avg P&L</th></tr>{stock_rows}</table></div>
<div class="card"><div class="ct">Trade log (most recent 50)</div>
<div style="overflow-x:auto"><table><tr><th>Stock</th><th>Theme</th><th>Entry</th><th>Exit</th><th style="text-align:center">Days</th><th style="text-align:center">Entry z</th><th style="text-align:center">Exit z</th><th style="text-align:right">P&L</th><th style="text-align:center">Result</th></tr>{trade_rows}</table></div></div>
</div>
<script>
const nd={nav_dates},nv={nav_vals},dv={dd_vals};
new Chart(document.getElementById('nc'),{{type:'line',data:{{labels:nd,datasets:[{{label:'NAV',data:nv,borderColor:'#1D9E75',borderWidth:1.5,pointRadius:0,tension:0.3,fill:false}},{{label:'Start',data:Array(nv.length).fill({capital}),borderColor:'#B4B2A9',borderWidth:1,borderDash:[4,4],pointRadius:0,fill:false}}]}},options:{{responsive:true,maintainAspectRatio:false,plugins:{{legend:{{display:false}}}},scales:{{x:{{ticks:{{maxTicksLimit:10,font:{{size:10}},color:'#888'}},grid:{{color:'rgba(0,0,0,0.05)'}}}},y:{{ticks:{{font:{{size:10}},color:'#888',callback:v=>'£'+v.toLocaleString()}},grid:{{color:'rgba(0,0,0,0.05)'}}}}}}}}}});
new Chart(document.getElementById('dc'),{{type:'line',data:{{labels:nd,datasets:[{{label:'DD',data:dv,borderColor:'#E24B4A',borderWidth:1,pointRadius:0,tension:0.3,fill:true,backgroundColor:'rgba(226,75,74,0.08)'}}]}},options:{{responsive:true,maintainAspectRatio:false,plugins:{{legend:{{display:false}}}},scales:{{x:{{display:false}},y:{{ticks:{{font:{{size:10}},color:'#888',callback:v=>v.toFixed(1)+'%'}},grid:{{color:'rgba(0,0,0,0.05)'}},max:0,min:-25}}}}}}}});
</script></body></html>"""

def save_outputs(nav_df, trade_df):
    nav_df.to_csv("backtest_nav.csv")
    trade_df.to_csv("backtest_trades.csv",index=False)
    print("  Saved: backtest_nav.csv")
    print("  Saved: backtest_trades.csv\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description="10-year backtest of the weekly scanner")
    p.add_argument("--capital",type=float,default=5000)
    p.add_argument("--since",default="2015-01-01")
    p.add_argument("--synthetic",action="store_true")
    p.add_argument("--verbose",action="store_true")
    p.add_argument("--report",action="store_true",help="Open HTML results in browser")
    args=p.parse_args()
    print(f"\n{'='*62}\n  10-YEAR BACKTEST  |  starting £{args.capital:,.0f}\n  {args.since} to {date.today()}\n{'='*62}\n")
    print("Loading price data...")
    prices=fetch_prices(args.since,synthetic=args.synthetic)
    print("Running backtest...")
    nav_df,trade_df=run_backtest(prices,capital=args.capital,verbose=args.verbose)
    print_results(nav_df,trade_df,args.capital)
    save_outputs(nav_df,trade_df)
    if args.report and len(trade_df)>0:
        html=generate_html_report(nav_df,trade_df,args.capital,args.since)
        rp=Path("backtest_report.html")
        rp.write_text(html,encoding="utf-8")
        print(f"  Report saved: backtest_report.html")
        import webbrowser,os
        webbrowser.open(f"file://{os.path.abspath(rp)}")
        print("  Opening in browser...")
