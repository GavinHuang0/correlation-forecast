"""Experiment 2A. Reconstruct overnight moves from historical SIP bars ending by 08:45 ET."""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from scripts import jump_response as jr, regime_history as grid, residual_breadth as prior
from scripts.forecast_transfer import ROOT, OUT, csv, common

bars = jr.bars
DEST = OUT/"shocks/features"
DOC = ROOT/"shocks/features"
DATE = "forecast_date"
EXCHANGE = "America/New_York"
FIRST = "2022-11-01"
LAST = "2026-06-30"
CUTOFF = 525


def source(paths, names, session):
    digest = prior.checked_paths(paths)
    for path in paths:
        manifest = common.load_json(path.with_suffix("").with_suffix(".manifest.json"))
        req = manifest["request"]
        if req["feed"] != "sip":
            raise ValueError("Different feed")
        if session == "premarket":
            if (manifest["session"] != session or set(req["symbols"]) != set(names) or
                    req["window_et"] != {"start_inclusive": "04:00", "end_exclusive": "09:00"}):
                raise ValueError(f"Unexpected PM input {path}")
    return digest


def rth(regular, records, dates, names):
    """For each origin, prior official close and prior 21-session daily realized volatility."""
    start = [d for d, _, _ in records].index(dates[0].strftime("%Y-%m-%d"))
    days, stamps, counts = grid.schedule(records[start-21:start+len(dates)-1])
    if start < 21 or not days[21:].equals(dates[:-1]) or days[-1] >= dates[-1]:
        raise ValueError("Unaligned lag schedule")
    active = regular.loc[regular.trade_date.isin(days)]
    prior.clock(active)
    if (active.duplicated(["timestamp_utc","symbol"]).any() or set(active.symbol)!=set(names)
            or not active.open.gt(0).all() or not active.timestamp_utc.isin(stamps).all()):
        raise ValueError("Invalid regular grid")
    close = pd.DataFrame(index=dates)
    sigma = pd.DataFrame(index=dates)
    for name, rows in active.groupby("symbol"):
        ret = grid.intraday(rows, stamps, counts)
        rv = np.add.reduceat(ret**2, np.r_[0, np.cumsum(counts)[:-1]])
        sigma[name] = np.sqrt(pd.Series(rv).rolling(21).mean().to_numpy()[20:])
        close[name] = rows.set_index("timestamp_utc").loc[stamps[np.cumsum(counts)-1][20:], "close"].to_numpy()
    if not (sigma.gt(0) & np.isfinite(sigma)).all().all():
        raise ValueError("Invalid regular scale")
    return close, sigma, days[20:], int((counts[20:] < 26).sum())


def premarket(pm, dates, names):
    """Latest print close and observed premarket path. Exact two-point response endpoints."""
    minute = prior.clock(pm)
    if ((minute < 240).any() or (minute+15 > 540).any() or
            pm.duplicated(["timestamp_utc","symbol"]).any() or not pm.symbol.isin(names).all()
            or not pm.trade_date.isin(dates).all() or not pm.open.gt(0).all()):
        raise ValueError("Invalid premarket grid")
    d = pm.assign(end=minute+15).loc[minute+15 <= CUTOFF].sort_values("timestamp_utc").copy()
    keys = ["trade_date","symbol"]
    def wide(values):
        return values.unstack("symbol").reindex(index=dates, columns=names)
    def exact(end):
        return wide(d.loc[d.end.eq(end)].set_index(keys).close)
    by = d.groupby(keys)
    # Each path starts at its first observed opening price. Missed prints span longer intervals.
    changes = np.log(d.close / by.close.shift().fillna(d.open))
    path = np.sqrt(wide(changes.pow(2).groupby([d.trade_date, d.symbol]).sum()))
    return dict(last=wide(by.close.last()), before=exact(510), after=exact(525),
                path=path, age=CUTOFF-wide(by.end.last()), count=wide(by.size()).fillna(0))


def peer_stats(x):
    """Exclude each stock from every peer statistic, retaining at least two observed peers."""
    n = x.notna().sum(axis=1).to_numpy()[:,None] - x.notna().astype(int)
    n = n.where(n >= 2)
    def exclude(a):
        return (a.sum(axis=1).to_numpy()[:,None] - a.fillna(0))/n
    center = exclude(x)
    return center, np.sqrt((exclude(x*x)-center**2).clip(lower=0)), exclude(np.sign(x)).abs()


def features(pm, close, sigma, pairs):
    stocks = sorted(p.stock for p in pairs)
    funds = sorted(set(p.benchmark for p in pairs))
    gap = np.log(pm["last"]/close)/sigma
    raw = gap[stocks]
    x = raw.clip(-5,5)
    y = gap[funds].clip(-5,5)
    before = np.log(pm["before"].SPY / close.SPY)/sigma.SPY
    resp = np.log(pm["after"]/pm["before"])/sigma
    path = pm["path"]/sigma
    spy = gap.SPY
    match = np.sign(x).mul(np.sign(spy),axis=0)
    market = pd.DataFrame(dict(m_gap=spy, m_abs=spy.abs(), m_down=(-spy).clip(lower=0),
        m_resp=resp.SPY, m_resp_abs=resp.SPY.abs(), m_path=path.SPY,
        m_reversal=-np.sign(before)*resp.SPY, m_breadth=np.sign(x).mean(axis=1).abs(),
        m_common=x.median(axis=1).abs(), m_disp=x.std(axis=1,ddof=0),
        m_tail=x.abs().gt(1).where(x.notna()).astype(float).mean(axis=1),
        m_fund=y.abs().median(axis=1), m_fund_disp=y.std(axis=1,ddof=0),
        m_align=match.gt(0).where(match.notna()).astype(float).mean(axis=1), m_n=x.count(axis=1),
        m_fund_n=y.count(axis=1), m_early=before, m_fresh=pm["age"][stocks].eq(0).sum(axis=1)))
    rows=[]
    for fund in funds:
        members = [p for p in pairs if p.benchmark==fund]
        center, spread, sign = peer_stats(x[[p.stock for p in members]])
        s = y[fund]
        for p in members:
            name=p.stock
            own=x[name]
            rows.append(pd.DataFrame(dict(stock=name, sector=p.sector,
                s_gap=s, s_abs=s.abs(), s_down=(-s).clip(lower=0), s_relative=(s-spy).abs(),
                s_breadth=sign[name], s_common=center[name].abs(), s_disp=spread[name],
                s_resp_abs=resp[fund].abs(), x_gap=own, x_abs=own.abs(), x_down=(-own).clip(lower=0),
                x_relative=(own-s).abs(), x_peer=(own-center[name]).abs(),
                x_resp_abs=resp[name].abs(), x_align=np.sign(own)*np.sign(s),
                x_path=path[name], x_age=pm["age"][name], x_count=pm["count"][name],
                s_age=pm["age"][fund], x_raw=raw[name])))
    def tidy(frame):
        df=frame.rename_axis(DATE).reset_index()
        if np.isinf(df.select_dtypes("number")).any().any():
            raise ValueError("Nonfinite shocks")
        return df
    return tidy(market), tidy(pd.concat(rows)).sort_values([DATE,"sector","stock"]).reset_index(drop=True)


def fresh_only(pm):
    """Keep counts but require the 08:30–08:45 bar for a usable price or path."""
    keep = pm["after"].notna()
    fresh = dict(pm)
    for field in ("last","path","age"):
        fresh[field] = pm[field].where(keep)
    pd.testing.assert_frame_equal(fresh["last"],pm["after"],check_dtype=False)
    return fresh


def run(fresh=False):
    records = grid.price.load_calendar_records(bars.DEFAULT_CALENDAR)
    dates = pd.DatetimeIndex([d for d,_,_ in records if FIRST<=d<=LAST], name=DATE)
    pairs = bars.load_pairs(bars.DEFAULT_CONFIG)
    names = sorted([p.stock for p in pairs]+sorted({p.benchmark for p in pairs})+["SPY"])
    if len(set(names)) != 36 or len(pairs)!=30 or len(dates)!=917:
        raise ValueError("Unexpected archive")
    paths=[bars.DEFAULT_EXTENDED_DIR/"premarket"/str(d.year)/(d.strftime("%Y-%m-%d")+".csv.gz") for d in dates]
    daily=[bars.DEFAULT_REGULAR_DIR/name/f"{chunk}.csv.gz" for name in names
           for chunk in (2022,2023,2024,2025,"2026-01-01_2026-06-30")]
    digests=dict(premarket=source(paths,names,"premarket"),regular=source(daily,names,"regular"))
    print("Hashed",len(paths),len(daily),flush=True)
    close,sigma,asof,short = rth(bars.read_bar_files(daily),records,dates,names)
    raw=bars.read_bar_files(paths)
    pm=premarket(raw,dates,names)
    if fresh:
        pm=fresh_only(pm)
    market,stocks=features(pm,close,sigma,pairs)
    prior_spy=pd.read_parquet(jr.OUTPUT)
    pd.testing.assert_series_equal(market[DATE],prior_spy[DATE])
    for series, label in [(market.m_early,"spy_overnight"),(market.m_resp,"resp_spy")]:
        np.testing.assert_allclose(series,prior_spy[label],equal_nan=True,atol=1e-10,rtol=0.)
    if len(stocks)!=len(dates)*30 or stocks.duplicated([DATE,"stock"]).any():
        raise ValueError("Invalid stock output")
    if fresh and (not market.m_fresh.equals(market.m_n) or stocks.x_age.dropna().ne(0).any()
                  or stocks.s_age.dropna().ne(0).any()):
        raise ValueError("Earlier mark in freshness check")
    items=[bars.DEFAULT_CONFIG,bars.DEFAULT_CALENDAR,jr.OUTPUT]
    coverage=[]
    prefix="fresh" if fresh else ""
    for label,table in (("market",market),("stocks",stocks)):
        path=DEST/f"{prefix}{label}.parquet"
        common.atomic_parquet(path,table)
        items.append(path)
        print(label,table.shape,table.isna().sum().to_dict(),flush=True)
        for year,frame in [("all",table),*table.groupby(table[DATE].dt.year)]:
            for k,z in frame.select_dtypes("number").items():
                coverage.append(dict(table=label,year=year,feature=k,rows=len(frame),missing=z.isna().sum(),
                         min=z.min(),q01=z.quantile(.01),median=z.median(),q99=z.quantile(.99),max=z.max()))
    csv(DOC/f"{prefix}coverage.csv",coverage)
    items.append(DOC/f"{prefix}coverage.csv")
    calendar=market[[DATE,"m_n","m_fund_n","m_fresh"]].assign(asof_session=asof)
    csv(DOC/f"{prefix}calendar.csv",calendar)
    items.append(DOC/f"{prefix}calendar.csv")
    common.atomic_json(DOC/f"{prefix}audit.json",dict(digests=digests,files={p.as_posix():common.sha256_file(p) for p in items},
        regular_files=len(daily),premarket_files=len(paths),days=len(dates),rows=len(stocks),first=FIRST,last=LAST,
        latest_close_et="08:45",early_closes=short,prior_min=str(asof.min().date()),prior_max=str(asof.max().date())))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--fresh",action="store_true")
    run(parser.parse_args().fresh)
