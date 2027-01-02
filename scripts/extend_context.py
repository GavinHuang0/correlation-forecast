"""Rebuild and test the 34 context predictors for the 2013 price extension."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import build_additional_quant_features as quant
from scripts import extend_context_fetch as source
from scripts import forecast_transfer as ft
from scripts.correlation_training import build_modeling_panel as schema

ROOT=source.ROOT
OUT=source.OUT.parent
PRICES=OUT.parent/"prices"
CAL=OUT.parent/"core/calendar.json"
OLD=ft.PATHS.panel.parent.parent/"training_v1/additional_quant_features.parquet"
KEYS=["forecast_date","sector","stock"]
FEATURES=[*schema.DENSE_CONTEXT_FEATURES,*schema.VOLATILITY_FEATURES,*schema.EXTENDED_FEATURES]
MARKET=schema.DENSE_CONTEXT_FEATURES[3:]
EXTENDED=schema.EXTENDED_FEATURES
REG=[*schema.DENSE_CONTEXT_FEATURES[:3],*schema.VOLATILITY_FEATURES]
MARKET_FILES=("fred_market_series.csv","macro_release_calendar.csv")
SEAM=pd.Timestamp("2016-01-04")


def compare(d,ref):
    left=ref.sort_values(KEYS).reset_index(drop=True)
    right=d.merge(left[KEYS],on=KEYS,how="inner",validate="1:1").sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(right[KEYS],left[KEYS],check_dtype=False)
    a,b=right[FEATURES].to_numpy(float),left[FEATURES].to_numpy(float)
    np.testing.assert_allclose(a,b,rtol=0,atol=1.e-12,equal_nan=True)
    return dict(rows=len(left),max_difference=np.nanmax(np.abs(a-b)))


def check_prices():
    """Independent source-comparison using only within-day returns and within-feed volume ratios."""
    path=PRICES/"raw/2016-01.parquet"
    raw=pd.read_parquet(path).rename(columns={"ticker":"symbol"})
    raw["timestamp_utc"]=raw.bin.dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    raw["trade_date"]=raw.bin.dt.normalize()
    raw["bar_start_et"]=raw.bin.dt.strftime("%H:%M:%S")
    days=quant.load_official_sessions(CAL)
    # February 1 carries the lagged values from January 29.
    days=days[(days>=SEAM)&(days<=pd.Timestamp("2016-02-01"))]
    expected=quant.load_expected_regular_interval_keys(CAL)
    alternate=quant.aggregate_regular_bars(raw,days,expected)
    baseline=pd.read_parquet(OUT/"controls.parquet")
    baseline=baseline[baseline.forecast_date.isin(days)]
    pairs=quant.load_pairs(quant.DEFAULT_CONFIG)
    symbols={p.stock for p in pairs}|{p.benchmark for p in pairs}
    rows=[]
    for name in sorted(symbols):
        left=alternate.loc[alternate.symbol==name].set_index("trade_date")
        fund=any(p.benchmark==name for p in pairs)
        stock=next(p.stock for p in pairs if p.benchmark==name or p.stock==name)
        right=baseline.loc[baseline.stock==stock].set_index("forecast_date")
        for field in ("lagged_realized_volatility","lagged_relative_daily_volume_20d"):
            series=right[("sector_" if fund else "")+field]
            frame=pd.DataFrame(dict(archived=left[field],sip=series)).dropna()
            if len(frame)<5:
                raise ValueError(f"Insufficient source comparison rows for {name}")
            delta=(frame.archived/frame.sip-1).abs()*100.
            rows.append(dict(symbol=name,feature=field,n=len(frame),corr=frame.archived.corr(frame.sip),
                             median_abs_pct=delta.median(),max_abs_pct=delta.max()))
    ft.csv(ROOT/"comparison.csv",rows)
    return path


def missing_extended(d):
    # The original supplement starts November 2022. Preserve missing inputs and false indicators.
    for name in EXTENDED:
        if name.endswith("_available"):
            if name not in d or not d[name].eq(0).all():
                raise ValueError("Extended-hours status mismatch")
        elif name not in d:
            d[name]=np.nan
        elif d[name].notna().any():
            raise ValueError("Unexpected extended-hours observation")
    return d


def paths_for(years):
    root=PRICES if min(years)<2016 else quant.DEFAULT_REGULAR_DIR
    pairs=quant.load_pairs(quant.DEFAULT_CONFIG)
    symbols=sorted({s for pair in pairs for s in (pair.stock,pair.benchmark)})
    paths=[root/s/f"{year}.csv.gz" for s in symbols for year in years]
    return paths,pairs


def build(years,official):
    files,pairs=paths_for(years)
    dates=quant.load_official_sessions(CAL)
    dates=dates[dates.year.isin(years)]
    # On the first 2016 forecast every regular-session input still depends only on 2015 prices.
    # No extra observed prices are appended. The official session grid supplies the forecast date.
    if max(years)==2015:
        dates=dates.append(pd.DatetimeIndex([SEAM]))
    keys=quant.load_expected_regular_interval_keys(CAL)
    bars=quant.read_bar_files(files)
    if not bars.trade_date.isin(dates).all():
        raise ValueError("Unexpected regular-session bar")
    local=bars.timestamp_utc.dt.tz_convert("America/New_York").dt.tz_localize(None)
    if not (local.dt.normalize().eq(bars.trade_date).all() and local.dt.strftime("%H:%M:%S").eq(bars.bar_start_et).all()):
        raise ValueError("Unexpected local timestamp")
    if not np.isfinite(bars.volume).all() or bars.volume.lt(0).any():
        raise ValueError("Invalid volume")
    result=quant.build_panel(bars,pd.DataFrame(),pd.DataFrame(),pairs=pairs,official_dir=official,
                             include_factor_feature=False,official_sessions=dates,expected_regular_interval_keys=keys)
    result=missing_extended(result)[KEYS+FEATURES]
    if len(result)!=30*len(dates) or result.duplicated(KEYS).any() or np.isinf(result[FEATURES].to_numpy(float)).any():
        raise ValueError("Missing or duplicate stock-date")
    return result,[*files,*(official/f for f in MARKET_FILES)]


def bridge(early,recent):
    """Carry the official market data across the feed seam without mixing price levels."""
    first=early.loc[early.forecast_date.eq(SEAM),KEYS+REG].set_index(KEYS)
    recent=recent.set_index(KEYS).copy()
    if len(first)!=30 or not first.index.isin(recent.index).all() or recent.loc[first.index,REG].notna().any().any():
        raise ValueError("Unexpected 2016 boundary in the reference feed")
    recent.loc[first.index,REG]=first
    recent=recent.reset_index()
    early=early.loc[early.forecast_date<SEAM]
    fred=pd.concat([pd.read_csv(p/"fred_market_series.csv",parse_dates=["date"])
                    for p in (source.OUT,quant.DEFAULT_OFFICIAL_DIR)],ignore_index=True)
    dates=pd.DatetimeIndex(sorted(pd.concat([early.forecast_date,recent.forecast_date]).unique()))
    f=fred.pivot(index="date",columns="series_id",values="value").reindex(dates).ffill()
    result=pd.concat([early,recent],ignore_index=True)
    updated={}
    for series in ("VIXCLS","DGS2","DGS5","DGS10"):
        n=1 if series=="VIXCLS" else 2
        name="vix" if n==1 else "treasury_"+series[3:]+"y"
        for suffix,x in [("",f[series]),("_change",f[series].diff())]:
            k=f"{name}{suffix}_lag{n}"
            expected=result.forecast_date.map(x.shift(n))
            ok=result[k].notna()
            np.testing.assert_allclose(result.loc[ok,k],expected[ok],rtol=0,atol=1.e-12)
            missing=(~ok)&expected.notna()
            if not result.loc[missing,"forecast_date"].isin(dates[dates>=SEAM][:3]).all():
                raise ValueError("Unexpected market-context hole")
            result.loc[missing,k]=expected[missing]
            updated[k]=int(missing.sum())
    return result,updated


def run_controls():
    d,files=build([2016,2017,2018],quant.DEFAULT_OFFICIAL_DIR)
    old=pd.read_parquet(OLD,columns=KEYS+FEATURES)
    ref=pd.read_parquet(ft.PATHS.panel,columns=KEYS+FEATURES)
    info=dict(archive=compare(d,old[old.forecast_date.dt.year<=2018]),
              training=compare(d,ref[ref.forecast_date.dt.year<=2018]))
    path=OUT/"controls.parquet"
    ft.common.atomic_parquet(path,d)
    files.extend([OLD,ft.PATHS.panel,path,CAL,quant.DEFAULT_CONFIG])
    info["hashes"]={p.as_posix():ft.common.sha256_file(p) for p in files}
    ft.common.atomic_json(ROOT/"controls.json",info)
    print(info["archive"],info["training"],flush=True)


def run():
    control=ROOT/"controls.json"
    if not control.is_file():
        run_controls()
    meta=json.loads(control.read_bytes())
    for name,digest in meta["hashes"].items():
        if ft.common.sha256_file(Path(name))!=digest:
            raise ValueError(f"Changed input {name}")
    recent=pd.read_parquet(OUT/"controls.parquet")
    early,files=build([2013,2014,2015],source.OUT)
    d,updated=bridge(early,recent)
    latest=pd.read_parquet(ft.PATHS.panel,columns=KEYS+FEATURES)
    check=compare(d,latest[latest.forecast_date.dt.year<=2018])
    if not d.loc[d.forecast_date.ge("2014-01-01"),MARKET].notna().all().all():
        raise ValueError("Incomplete macro series")
    coverage=d.groupby(["sector",d.forecast_date.dt.year.rename("year")])[FEATURES].count()
    coverage["rows"]=d.groupby(["sector",d.forecast_date.dt.year]).size()
    ft.csv(ROOT/"coverage.csv",coverage.reset_index())
    path=OUT/"features.parquet"
    ft.common.atomic_parquet(path,d)
    files.extend([control,path,ROOT/"sources.json",ROOT/"coverage.csv",check_prices(),ROOT/"comparison.csv"])
    report=dict(rows=len(d),columns=FEATURES,overlap=check,market_seam_changes=updated,
                files={p.as_posix():ft.common.sha256_file(p) for p in files})
    ft.common.atomic_json(ROOT/"audit.json",report)
    print(check,updated,len(d),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--controls",action="store_true")
    args=parser.parse_args()
    run_controls() if args.controls else run()
