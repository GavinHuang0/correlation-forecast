"""Extend 1F.2 core, lags and official common-grid outcomes without editing the v2 archive."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
import pandas as pd

from scripts import expansion_core as previous, forecast_transfer as ft
from scripts.correlation_training import build_modeling_panel as schema
from scripts.extend_core_calendar import OUT, CALENDAR
from scripts.transfer_history import price, target, overnight, session_bounds, sector_history

ROOT=ft.ROOT/"extension/core"
PRICES=OUT.parent/"prices"
DATE="forecast_date"
START=pd.Timestamp("2017-12-28")
# Extra sessions after the overlap test are needed for all five-day targets.
THROUGH=pd.Timestamp("2018-04-12")
CHECK_END=pd.Timestamp("2018-03-31")
ETF=schema.ETF_PAIR_FEATURES+schema.SECTOR_STATE_FEATURES
LOO=schema.LOO_PAIR_FEATURES+schema.SECTOR_STATE_FEATURES
SPECS=ft.core.target_specs()


def snapshot(symbols,control):
    """2016 onward is always the original, checked Alpaca regular-session archive."""
    files=price.snapshot_completed_chunks(target.DEFAULT_REGULAR_DIR,symbols,
        verify_hashes=True,build_calendar_path=CALENDAR)
    for symbol in symbols:
        recent=tuple(v for v in files[symbol] if v.csv_path.name[:4] in {"2016","2017","2018"})
        if len(recent)!=3:
            raise ValueError(f"Missing old data for {symbol}")
        history=[]
        if not control:
            for year in range(2013,2016):
                path=PRICES/symbol/f"{year}.csv.gz"
                history.append(price.InputChunk(path,path.with_suffix(".manifest.json"),price.sha256_file(path),0))
        files[symbol]=(*history,*recent)
    return files


def gridded(bars,dates,bounds):
    """Preserve the existing lag contract. Earlier overnight anchors must be exact."""
    local=bars.timestamp_utc.dt.tz_convert("America/New_York")
    if not (local.dt.tz_localize(None).dt.normalize().eq(bars.trade_date).all()
        and local.dt.strftime("%H:%M:%S").eq(bars.bar_start_et).all()
        and local.dt.minute.mod(15).eq(0).all()):
        raise ValueError("Incorrect local grid")
    b=bounds.reindex(bars.trade_date)
    if b.isna().any().any() or (bars.bar_start_et.to_numpy()<b.opening.to_numpy()).any() or (
            bars.bar_start_et.to_numpy()>b.final.to_numpy()).any():
        raise ValueError("Off-session bar")
    regular,full=previous.intervals(bars,dates)
    gaps=overnight(bars,bounds)
    # Prevent a missing opening or closing bar from being interpreted as a genuine overnight move.
    bad=full.interval_key.eq("overnight") & full.trade_date.lt("2016-01-05") & full.trade_date.map(gaps).isna()
    full=full.loc[~bad].reset_index(drop=True)
    return regular,full,gaps


def seam(paths):
    rows=[pd.read_parquet(path) for path in paths]
    dec=rows[0].loc[rows[0].bin.eq("2015-12-31 15:45:00")].set_index("ticker").close
    jan=rows[1].loc[rows[1].bin.eq("2016-01-04 09:30:00")].set_index("ticker").open
    return np.log(jan/dec)


def adjustment(archive):
    """Recover dividend adjustment directly from the archived daily factors."""
    rows=json.loads(archive.read_bytes())["rows"]
    factors={r["date"]:r["adjclose"]/r["close"] for r in rows
             if r["date"] in ("2015-12-31","2016-01-04")}
    return np.log(factors["2016-01-04"]/factors["2015-12-31"])


def group_panel(group,control):
    symbols=[*group.stocks,group.benchmark]
    records=price.calendar_records_in_range(price.load_calendar_records(CALENDAR),
        "2016-01-01" if control else "2013-01-01",str(THROUGH.date()))
    dates=pd.DatetimeIndex(r[0] for r in records)
    bounds=session_bounds(records)
    keys=[price.expected_interval_keys(records,include_overnight=k) for k in (False,True)]
    snap=snapshot(symbols,control)
    sources={p.csv_path.as_posix():p.csv_sha256 for chunks in snap.values() for p in chunks}
    rth,full,gaps={},{},{}
    for symbol in symbols:
        bars=price.read_symbol_bars(snap[symbol],symbol,end=THROUGH.date())
        rth[symbol],full[symbol],gaps[symbol]=gridded(bars,dates,bounds)
    gaps=pd.DataFrame(gaps,index=dates)
    detail=[]
    if not control:
        raw=[PRICES/"raw"/(m+".parquet") for m in ("2015-12","2016-01")]
        sources.update({p.as_posix():price.sha256_file(p) for p in raw})
        before=seam(raw)
        for symbol in symbols:
            s=gaps[symbol]
            change=s.loc["2016-01-04"]
            source=PRICES/"actions"/(symbol+".json")
            sources[source.as_posix()]=price.sha256_file(source)
            adjust=adjustment(source)
            dx=(change-before[symbol]-adjust)*10000
            if not np.isfinite(dx) or abs(dx)>.10:
                raise ValueError(f"Audit overnight source bridge for {symbol}: {dx:.4f} bp")
            history=s.loc[:"2016-01-04"]
            peak=history.abs().idxmax()
            if history.abs().max()>.40:
                raise ValueError(f"Review possible split for {symbol} on {peak}")
            detail.append(dict(ticker=symbol,overnight=change,raw_return=before[symbol],adjust=adjust,diff_bp=dx,
                               largest_abs=history.abs().max(),peak=peak,
                               overnight_count=history.count(),expected=len(history)-1))
    # All six stocks enter only their own sector's 15 pairwise relationships.
    core,_=price.build_core_panel(full,[group],dates.copy(),min_exponential_valid=490,
        min_exponential_weight_fraction=.99,minimum_sector_pair_fraction=1.,require_complete=False,
        expected_keys=keys[1])
    core=core.rename(columns={k:"etf_"+k for k in price.FEATURE_COLUMNS if not k.startswith("sector_")})
    dense=target.build_targets(rth,full,[group],dates.copy(),*keys)
    lag=sector_history(dense,group,gaps.rename_axis(DATE))
    d=core.merge(dense,on=schema.KEYS,validate="1:1").merge(lag,on=ft.KEYS,validate="1:1")
    d=d.loc[d[DATE]<=CHECK_END].copy()
    d=d.sort_values(ft.KEYS).reset_index(drop=True)
    return d,sources,detail


def split(d):
    """Strict reference ETF core, and an isolated support sensitivity for SOXX gaps."""
    main=d[ETF].notna().all(axis=1)
    sensitivity=~main & d[LOO].notna().all(axis=1) & d.benchmark.eq("SOXX") & d[DATE].lt(START)
    return d[main].reset_index(drop=True),d[sensitivity].reset_index(drop=True)


def coverage(d,case):
    rows=[]
    for (sector,year),x in d[d[DATE]<START].groupby(["sector",d[DATE].dt.year]):
        for s in SPECS:
            if case=="peer_only" and s.benchmark=="etf":
                continue
            ok=x[s.response_column].notna() & x[s.persistence_column].notna()
            y=x[ok]
            rows.append(dict(case=case,sector=sector,year=year,target=s.name,rows=len(x),
                usable=len(y),dates=y[DATE].nunique(),first=y[DATE].min(),last=y[DATE].max(),
                complete_core=y[list(s.core_features)].notna().all(axis=1).sum(),
                all_lags=y[[s.benchmark+"_r"+str(k) for k in (1,5,21)]].notna().all(axis=1).sum()))
    return rows


def support(d,dates):
    """Stock-level opportunities lost at each filter, measured on all post-warm-up dates."""
    x=d[d[DATE].ge(dates[501]) & d[DATE].lt(START)].copy()
    if len(x)!=6*int((dates[501:]<START).sum()):
        raise ValueError("Unexplained stock-day loss before eligibility checks")
    rows=[]
    for (sector,year),g in x.groupby(["sector",x[DATE].dt.year]):
        etf=g[ETF].notna().all(axis=1)
        loo=g[LOO].notna().all(axis=1)
        state=g[schema.SECTOR_STATE_FEATURES].notna().all(axis=1)
        for s in SPECS:
            label=g[s.response_column].notna()
            lag=label & g[s.persistence_column].notna()
            main=lag & etf
            extra=lag & loo & ~etf & g.benchmark.eq("SOXX") & (s.benchmark=="loo")
            loss=[(~label).sum(), (label & ~lag).sum(), (lag & ~state).sum(),
                  (lag & state & ~etf).sum()]
            if sum(loss)+main.sum()!=len(g) or extra.sum()>loss[-1]:
                raise ValueError("Inconsistent eligibility accounting")
            rows.append(dict(sector=sector,year=year,target=s.name,opportunities=len(g),
                     missing_label=loss[0],missing_persistence=loss[1],missing_sector=loss[2],
                     missing_etf_pair=loss[3],main=main.sum(),extra_peer=extra.sum()))
    return rows


def compare(d,baseline,sector):
    a=d[d[DATE]>=START].sort_values(ft.KEYS).reset_index(drop=True)
    b=baseline[(baseline.sector==sector)&(baseline[DATE]<=CHECK_END)][a.columns].sort_values(ft.KEYS).reset_index(drop=True)
    if b.empty:
        raise ValueError(f"Missing control {sector}")
    pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,rtol=0,atol=1e-10)
    numeric=a.select_dtypes(include="number").columns
    return dict(sector=sector,rows=len(a),dates=a[DATE].nunique(),columns=len(numeric),
                maximum_difference=(a[numeric]-b[numeric]).abs().max().max())


def run(workers=4,control=False):
    groups=price.load_sectors(target.DEFAULT_CONFIG)
    files={p.as_posix():price.sha256_file(p) for p in (CALENDAR,target.DEFAULT_CONFIG,ft.PATHS.panel,ft.hist.OUTPUT)}
    baseline=ft.load()
    dates=price.load_official_sessions(CALENDAR)
    checks,parts,sensitivity,bridges,eligibility=[],[],[],[],[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs={g.name:pool.submit(group_panel,g,control) for g in groups}
        for name,task in jobs.items():
            panel,sources,detail=task.result()
            files.update(sources)
            d,extra=split(panel)
            checks.append(compare(d,baseline,name))
            if not control:
                eligibility.extend(support(panel,dates))
            parts.append(d)
            sensitivity.append(extra)
            bridges.extend(detail)
            print(name,len(d),len(extra),checks[-1],flush=True)
    if control:
        return
    rows=[]
    for case,key,values in [("main","dense",parts),("peer_only","semiconductor_loo",sensitivity)]:
        out=pd.concat(values,ignore_index=True).sort_values(ft.KEYS).reset_index(drop=True)
        if not out.empty:
            ft.core.validate_panel_information_set(out)
            idx=dates.get_indexer(out[DATE])
            if (idx<501).any() or not np.array_equal(dates[idx-1],out.asof_session):
                raise ValueError("Wrong predictor timing or truncated warm-up")
            for prefix in ("etf","loo"):
                for k,lag in [(1,"d"),(5,"w"),(21,"m")]:
                    np.testing.assert_allclose(out[f"{prefix}_r{k}"],out[f"{prefix}_rth_rc_{lag}"],
                                               rtol=0,atol=1e-10,equal_nan=True)
            rows.extend(coverage(out,case))
        path=OUT/(key+".parquet")
        ft.common.atomic_parquet(path,out)
        files[path.as_posix()]=price.sha256_file(path)
        print(key,out.shape,out[DATE].min(),out[DATE].max(),flush=True)
    ft.csv(ROOT/"coverage.csv",rows)
    ft.csv(ROOT/"eligibility.csv",eligibility)
    ft.csv(ROOT/"bridge.csv",bridges)
    ft.common.atomic_text(ROOT/"controls.csv",pd.DataFrame(checks).to_csv(index=False,float_format="%.12g",lineterminator="\n"))
    ft.common.atomic_json(ROOT/"audit.json",dict(files=files,records=checks))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs",type=int,default=4)
    parser.add_argument("--control",action="store_true")
    args=parser.parse_args()
    run(args.jobs,args.control)
