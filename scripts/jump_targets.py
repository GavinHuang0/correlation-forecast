"""Broad co-movement outcomes and strictly lagged price predictors on a fixed universe."""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import regime_history as hist
from scripts.forecast_transfer import PATHS, ROOT, OUT, common, csv

RESULTS = ROOT / "jumps"
OUTPUT = OUT / "jumps"
DATE = "forecast_date"
START = pd.Timestamp("2022-11-01")
LIMIT = pd.Timestamp("2026-06-30")
PRICE = ["prior5","prior21","prior1","market_move","market_abs","relative_vol","vix","vix_change"]


def pair_means(a, tags):
    """Equal pair weighting, normalizing the summed moments once per window."""
    n = len(tags)
    var = np.diagonal(a, axis1=1, axis2=2)
    if a.shape[1:] != (n,n) or not np.isfinite(a).all() or (var <= 0).any():
        raise ValueError("Invalid realized moments")
    sig = np.sqrt(var)
    i,j = np.triu_indices(n, k=1)
    cross = np.asarray(tags)[i] != np.asarray(tags)[j]
    if not cross.any():
        raise ValueError("Missing cross-sector observations")
    corr = a[:,i,j]/(sig[:,i]*sig[:,j])
    if np.abs(corr).max() > 1 + 1e-10:
        raise ValueError("Invalid correlation")
    return corr.mean(axis=1), corr[:,cross].mean(axis=1)


def window(products, positions, length):
    if positions.min()<0 or positions.max()+length>len(products):
        raise ValueError("Insufficient sessions")
    return np.stack([products[k:k+length].sum(axis=0) for k in positions])


def half(dates):
    return dates.year*2 + (dates.month>6).astype(int)


def outcomes(dates, products, tags, length, first=21):
    if length not in (1,5) or len(dates)!=len(products) or first<21:
        raise ValueError("Invalid grid")
    start = np.arange(first,len(dates)-length+1)
    valid = half(dates[start]) == half(dates[start+length-1])
    start = start[valid]
    out = pd.DataFrame({DATE:dates[start], "end_date":dates[start+length-1]})
    for n in (1,5,21):
        market,cross = pair_means(window(products,start-n,n),tags)
        out[f"prior{n}"] = market
        if n==5:
            out["cross_prior"] = cross
    out["actual"], out["cross_actual"] = pair_means(window(products,start,length),tags)
    out["change"] = out.actual - out.prior5
    out["cross_change"] = out.cross_actual - out.cross_prior
    return out


def build():
    price, cfg = hist.price, hist.target
    groups = price.load_sectors(cfg.DEFAULT_CONFIG)
    sectors = {s:g.name for g in groups for s in g.stocks}
    symbols = sorted(sectors)
    if len(symbols)!=30 or len(groups)!=5:
        raise ValueError("Wrong universe")
    records = price.load_calendar_records(cfg.DEFAULT_CALENDAR)
    ix = [d for d, _, _ in records].index(str(START.date()))-21
    dates, stamps, counts = hist.schedule(records[ix:])
    if dates[-1] != LIMIT or dates[21] != START:
        raise ValueError("Changed calendar")
    snap = price.snapshot_completed_chunks(cfg.DEFAULT_REGULAR_DIR, symbols,verify_hashes=True,
                                           build_calendar_path=cfg.DEFAULT_CALENDAR)
    chunks = {s:[c for c in snap[s] if c.csv_path.name[:4] >= str(dates[0].year)] for s in symbols}
    bars = np.column_stack([hist.intraday(price.read_symbol_bars(chunks[s],s,end=dates[-1].date()),
                                           stamps, counts) for s in symbols])
    products = hist.moments(bars,counts)
    context = pd.read_parquet(PATHS.panel,columns=[DATE,"asof_session","stock","vix_lag1","vix_change_lag1",
                                   "history_etf_stock_rth_log_return_lag1","target_etf_t1_stock_realized_variance"],
                              filters=[(DATE,">=",START)])
    if not context.groupby(DATE).stock.nunique().eq(30).all():
        raise ValueError("Incomplete panel")
    stockvar = context.pivot(index=DATE, columns="stock", values="target_etf_t1_stock_realized_variance")
    np.testing.assert_allclose(np.diagonal(products[21:],axis1=1,axis2=2),
                               stockvar.loc[dates[21:],symbols],rtol=1e-9,atol=1e-13)
    lag = context.groupby(DATE).first().reindex(dates[21:])
    if not np.array_equal(lag.asof_session,dates[20:-1]):
        raise ValueError("Non-lagged market controls")
    prev = pd.DataFrame(index=dates[21:])
    prev["market_move"] = context.groupby(DATE).history_etf_stock_rth_log_return_lag1.mean()
    prev["market_abs"] = prev.market_move.abs()
    prev["vix"] = np.log(lag.vix_lag1)
    prev["vix_change"] = lag.vix_change_lag1
    rv = pd.Series(np.median(np.diagonal(products,axis1=1,axis2=2),axis=1),index=dates)
    prev["relative_vol"] = .5*np.log(rv.rolling(5).mean().shift(1)/rv.rolling(21).mean().shift(1))
    other = OUT / "regimes/history.parquet"
    earlier = pd.read_parquet(other).groupby(DATE).first()
    report, paths = [], []
    for length in (1,5):
        df = outcomes(dates,products,[sectors[s] for s in symbols],length)
        df = df.join(prev,on=DATE)
        if not np.isfinite(df[PRICE]).all().all():
            raise ValueError("Price or timing gaps")
        for n in (5,21):
            np.testing.assert_allclose(df[f"prior{n}"], earlier.loc[df.forecast_date,f"m_mean{n}"],atol=1e-12,rtol=0)
        for part, block in df.groupby(half(pd.DatetimeIndex(df.forecast_date))):
            report.append(dict(horizon=length, year=int(part)//2, half=1+int(part)%2,
                         dates=len(block),first=block.forecast_date.min(),last=block.end_date.max(),
                         mean=block.actual.mean(), change=block.change.mean(),
                         jumps10=block.change.ge(.1).sum(), jumps15=block.change.ge(.15).sum(),
                         jumps20=block.change.ge(.2).sum(),cross15=block.cross_change.ge(.15).sum()))
        path = OUTPUT/f"market{length}.parquet"
        common.atomic_parquet(path,df)
        paths.append(path)
    csv(RESULTS/"target_counts.csv",report)
    common.atomic_json(RESULTS/"targets.json",dict(stocks=symbols,pairs=435,cross_pairs=360,
        sessions=len(dates),bars=len(stamps)*len(symbols),
        inputs={p.as_posix():common.sha256_file(p) for p in [PATHS.panel,other,cfg.DEFAULT_CALENDAR,cfg.DEFAULT_CONFIG,*paths]},
        bars_sha256={c.csv_path.as_posix():c.csv_sha256 for chunk in chunks.values() for c in chunk}))
    print(pd.DataFrame(report).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        build()
