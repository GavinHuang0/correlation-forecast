"""Measure common pre-open shocks around 08:30 ET from completed 15-minute bars."""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts import component_history as history, regime_history as grid
from scripts import residual_breadth as breadth, transfer_calibration as cal
from scripts.forecast_transfer import ROOT, OUT, common, csv

bars = breadth.bars
OUTPUT = OUT / "jumps/response.parquet"
RESULTS = ROOT / "jumps/response"
FIRST = pd.Timestamp("2022-11-01")
STARTS = ("08:00:00", "08:15:00", "08:30:00")


def prior_spy(regular, records, dates):
    """Use only the previous 21 complete regular sessions, including shortened dates."""
    first = [d for d, _, _ in records].index(dates[0].strftime("%Y-%m-%d"))
    if first < 21:
        raise ValueError("Insufficient SPY history")
    prior, stamps, counts = grid.schedule(records[first-21:first-1+len(dates)])
    if not prior[21:].equals(dates[:-1]) or prior[-1] >= dates[-1]:
        raise ValueError("Misaligned SPY schedule")
    rth = regular[regular.trade_date.isin(prior)]
    if not rth.symbol.eq("SPY").all():
        raise ValueError("Expected only SPY")
    breadth.clock(rth)
    returns = grid.intraday(rth, stamps, counts)
    daily = np.add.reduceat(returns**2, np.r_[0, np.cumsum(counts)[:-1]])
    sigma = np.sqrt(pd.Series(daily).rolling(21).mean().iloc[20:].to_numpy())
    final = stamps[np.cumsum(counts)-1][20:]
    close = rth.set_index("timestamp_utc").loc[final,"close"].to_numpy()
    if not (np.isfinite(sigma) & (sigma > 0) & np.isfinite(close) & (close > 0)).all():
        raise ValueError("Invalid SPY volatility or prior close")
    return pd.DataFrame({"scale":sigma, "close":close, "asof":prior[20:]}, index=dates)


def marks(pm, dates, names):
    """Use raw timestamps to select starts. Ignore every bar starting at or after 08:45."""
    et = pm.timestamp_utc.dt.tz_convert("America/New_York")
    sel = pm[et.dt.strftime("%H:%M:%S").isin(STARTS)]
    clock = breadth.clock(sel)
    if ((clock+15 > 525).any() or not sel.symbol.isin(names).all() or
            not sel.trade_date.isin(dates).all() or sel.duplicated(["symbol","timestamp_utc"]).any()):
        raise ValueError("Invalid pre-open bar grid")
    output = {}
    for label, start in zip(("0815", "0830", "0845"), STARTS, strict=True):
        chunk = sel[sel.bar_start_et.eq(start)]
        output[label] = chunk.pivot(index="trade_date",columns="symbol",values="close").reindex(
            index=dates, columns=names)
    return output


def interval(left, right, stock_sigma, spy_sigma, funds):
    """Log change from adjacent bars. Retain missing pairs as missing, never carry a price."""
    if (not left.index.equals(right.index) or not left.columns.equals(right.columns)
            or not left.index.equals(stock_sigma.index) or not left.index.equals(spy_sigma.index)
            or not stock_sigma.gt(0).all().all() or not spy_sigma.gt(0).all()):
        raise ValueError("Check input alignment or scales")
    returns = np.log(right/left)
    stocks = returns[stock_sigma.columns].div(stock_sigma).clip(-5,5)
    spy = returns.SPY / spy_sigma
    sector = returns[funds]
    signs = np.sign(stocks)
    with_spy = signs.mul(np.sign(spy),axis=0)
    matched = with_spy.gt(0).where(with_spy.notna()).astype(float).mean(axis=1)
    out = pd.DataFrame({
        "spy":spy, "abs_spy":spy.abs(), "down":(-spy).clip(lower=0),
        "breadth":signs.mean(axis=1).abs(), "size":stocks.mean(axis=1).abs(),
        "dispersion":stocks.std(axis=1,ddof=0), "align":matched,
        "n":stocks.count(axis=1), "sector_n":sector.count(axis=1),
        "sectors":np.sign(sector).mean(axis=1).abs(),
    })
    return out


def response(points, scales, spy, etfs):
    pre = interval(points["0815"],points["0830"],scales,spy.scale,etfs)
    post = interval(points["0830"],points["0845"],scales,spy.scale,etfs)
    out = pd.concat([pre.add_prefix("pre_"),post.add_prefix("resp_")],axis=1)
    out["resp_minus_pre"] = out.resp_abs_spy-out.pre_abs_spy
    out["spy_overnight"] = np.log(points["0830"].SPY/spy.close)/spy.scale
    out["abs_overnight"] = out.spy_overnight.abs()
    if np.isinf(out.to_numpy()).any():
        raise ValueError("Nonfinite pre-open shock")
    return out.rename_axis("forecast_date").reset_index()


def main():
    sessions = cal.cal.sessions()
    dates = sessions[sessions >= FIRST]
    if len(dates)!=917 or dates[-1]!=pd.Timestamp("2026-06-30"):
        raise ValueError("Unexpected calendar")
    records = grid.price.load_calendar_records(bars.DEFAULT_CALENDAR)
    pairs = bars.load_pairs(bars.DEFAULT_CONFIG)
    stocks = sorted([p.stock for p in pairs])
    etfs = sorted({p.benchmark for p in pairs})
    names = stocks+etfs+["SPY"]
    if len(set(names))!=36 or len(stocks)!=30 or len(etfs)!=5:
        raise ValueError("Expected the 30-stock universe with five ETFs and SPY")
    paths = [bars.DEFAULT_EXTENDED_DIR/"premarket"/str(day.year)/(day.strftime("%Y-%m-%d")+".csv.gz")
             for day in dates]
    spy_files = sorted(f for f in (bars.DEFAULT_REGULAR_DIR/"SPY").glob("*.csv.gz")
                       if FIRST.year <= int(f.name[:4]) <= dates[-1].year)
    digests = dict(premarket=breadth.checked_paths(paths), spy_regular=breadth.checked_paths(spy_files))
    for f in paths:
        m = common.load_json(f.with_suffix("").with_suffix(".manifest.json"))
        req = m["request"]
        if (req["feed"]!="sip" or set(req["symbols"])!=set(names) or m["session"]!="premarket"
                or req["window_et"]!={"start_inclusive":"04:00","end_exclusive":"09:00"}):
            raise ValueError(f"Unexpected premarket manifest {f}")
    spy = prior_spy(bars.read_bar_files(spy_files), records, dates)
    if not np.array_equal(spy["asof"],sessions[sessions.get_indexer(dates)-1]):
        raise ValueError("SPY lag disagrees with exchange calendar")
    src = common.load_json(history.ROOT/"audit.json")["sha256"]
    if common.sha256_file(history.OUTPUT)!=src[history.OUTPUT.as_posix()]:
        raise ValueError("Prior component history changed")
    hist = pd.read_parquet(history.OUTPUT,columns=["forecast_date","stock","etf_var21"])
    scales = np.sqrt(hist.pivot(index="forecast_date",columns="stock",values="etf_var21").loc[dates,stocks])
    pm = bars.read_bar_files(paths)
    points = marks(pm,dates,names)
    result = response(points,scales,spy,etfs)
    if not pd.DatetimeIndex(result.forecast_date).equals(dates):
        raise ValueError("Missing daily rows")
    common.atomic_parquet(OUTPUT,result)
    coverage = []
    for window, index in [("all",result.index), *result.groupby(result.forecast_date.dt.year).groups.items()]:
        for col in result.columns[1:]:
            values = result.loc[index,col]
            coverage.append(dict(period=str(window),feature=col,dates=len(values),missing=values.isna().sum(),
                                 minimum=values.min(),median=values.median(),mean=values.mean(),maximum=values.max()))
    csv(RESULTS/"coverage.csv",coverage)
    csv(RESULTS/"pairs.csv",result[["forecast_date","pre_n","resp_n","pre_sector_n","resp_sector_n"]])
    common.atomic_json(RESULTS/"audit.json",dict(input_digests=digests,
            files_sha256={f.as_posix():common.sha256_file(f) for f in [
                bars.DEFAULT_CONFIG,bars.DEFAULT_CALENDAR,history.OUTPUT,OUTPUT]},
            origins=len(dates),earliest=str(dates.min().date()),latest=str(dates.max().date()),
            prior_regular_through=str(spy["asof"].max().date()), premarket_days=len(paths),
            prior_spy_files=len(spy_files), bar_starts_et=list(STARTS),latest_close_et="08:45",
            missing=result.isna().sum().to_dict()))
    print(pd.DataFrame(coverage).query("period=='all'").round(5).to_string(index=False))


if __name__=="__main__":
    main()
