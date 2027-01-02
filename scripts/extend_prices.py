"""Build adjusted regular-session input bars for experiment 1F.2 and audit overlap."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.extend_prices_fetch import DATA,DEST,NAMES,RAW,REV,ET,SECTORS
from scripts.extend_prices_actions import ACTIONS
from scripts.learning_source import SIP

CALENDAR=DATA.parent/"core/calendar.json"
JOIN=pd.Timestamp("2016-01-04")
LAST=pd.Timestamp("2015-12-31")
START=pd.Timestamp("2013-01-02")


def schedule():
    raw=pd.DataFrame(json.loads(CALENDAR.read_bytes())["sessions"])
    raw=raw[raw.date.between("2013-01-01","2016-01-31")]
    if raw.date.duplicated().any() or not raw.open.eq("09:30").all() or len(raw)!=775:
        raise ValueError("Unexpected session grid")
    times=pd.to_datetime(raw.date+" "+raw.close)
    minutes=(times-times.dt.normalize()).dt.total_seconds()/60-570
    if not minutes.isin([390,210]).all():
        raise ValueError("Unexpected close")
    sizes=pd.Series((minutes/15).astype(int).values,index=pd.to_datetime(raw.date))
    bins=pd.DatetimeIndex(np.concatenate([pd.date_range(d+pd.Timedelta(hours=9,minutes=30),periods=n,
                    freq="15min").values for d,n in sizes.items()]))
    return sizes,bins


def read(m):
    d=pd.read_parquet(RAW/f"{m}.parquet")
    if set(d.ticker)!=set(NAMES) or d.duplicated(["ticker","bin"]).any():
        raise ValueError(f"Invalid raw keys {m}")
    return d


def factors(item,dates):
    """Change daily ratios only on ex dates. Stock splits apply before the ex date."""
    daily=pd.DataFrame(item["rows"]).set_index("date")
    daily.index=pd.to_datetime(daily.index)
    q=daily.reindex(dates)
    if not np.isfinite(q[["close","adjclose"]]).all().all() or (q[["close","adjclose"]]<=0).any().any():
        raise ValueError(f"Missing daily quote {item['symbol']}")
    ratio=q.adjclose/q.close
    changes=ratio/ratio.shift(1)
    split=pd.Series(1.,index=dates)
    actions=item["events"]
    def ex(x):
        return pd.Timestamp(x["date"],unit="s",tz="UTC").tz_convert(ET).tz_localize(None).normalize()
    dividends={ex(x) for x in actions.get("dividends",{}).values() if dates[0]<ex(x)<=dates[-1]}
    if dividends!=set(changes.index[(changes-1.).abs()>1e-5]):
        raise ValueError(f"Inconsistent distributions for {item['symbol']}")
    changes=changes.where(changes.index.isin(dividends),1.)
    for x in actions.get("splits",{}).values():
        if dates[0]<ex(x)<=JOIN:
            if ex(x) not in dates:
                raise ValueError("Off-calendar split")
            split.loc[split.index<ex(x)]*=x["numerator"]/x["denominator"]
    adjustments=changes.cumprod()
    adjustments/=adjustments.loc[JOIN]
    return pd.DataFrame(dict(adjust=adjustments/split,split=split,div_ratio=changes,daily_close=q.close))


def quotes(symbol):
    return json.loads((ACTIONS/f"{symbol}.json").read_bytes())


def anchor(df,symbol,date_factors):
    """Use the first common open for prices and infer the integer unit ratio on volumes."""
    early=df.loc[df.ticker.eq(symbol)].set_index("bin").sort_index()
    jan=early.loc[JOIN:]
    ref=pd.read_csv(SIP/symbol/"2016.csv.gz",usecols=["timestamp_et","open","close","volume"],nrows=19*26)
    ref=ref.set_index(pd.to_datetime(ref.timestamp_et,utc=True).dt.tz_convert(ET).dt.tz_localize(None))
    first=JOIN+pd.Timedelta(minutes=570)
    close=LAST+pd.Timedelta(minutes=945)
    if first not in jan.index or first not in ref.index or close not in early.index:
        raise ValueError(f"No bridge for {symbol}")
    vol=ref.groupby(ref.index.normalize()).volume.sum()/jan.groupby(jan.index.normalize()).volume.sum()
    unit=int(round(vol.median()))
    if unit<1 or abs(vol.median()/unit-1)>.08:
        raise ValueError(f"Unclear volume scaling {symbol}")
    div=date_factors.loc[JOIN,"div_ratio"]
    ratio=ref.loc[first,"open"]/jan.loc[first,"open"]
    bridge=dict(symbol=symbol,raw_open=jan.loc[first,"open"],raw_close=early.loc[close,"close"],
                alpaca_open=ref.loc[first,"open"],price_ratio=ratio,div_ratio=div,vol_ratio=unit)
    # Preserve the within-session definition even where a bin is missing.
    def intervals(price):
        aligned=price.reindex(ref.index)
        prev=aligned.close.shift(1).where(ref.index.time!=first.time(),aligned.open)
        return np.log(aligned.close/prev)
    q=pd.concat([intervals(jan).rename("public"),intervals(ref).rename("sip")],axis=1).dropna()
    dif=(q.public-q.sip).abs()*1e4
    overlap=dict(symbol=symbol,bins=len(jan),returns=len(q),corr=q.public.corr(q.sip),
               median_bp=dif.median(),p95_bp=dif.quantile(.95),max_bp=dif.max(),
               vol_median=vol.median(),vol_p10=vol.quantile(.1),vol_p90=vol.quantile(.9))
    return bridge,overlap


def align(bars,action,bridge):
    px=action.loc[bars.bin.dt.normalize()]
    result=bars[["bin","open","close","volume"]].copy()
    for k in ("open","close"):
        result[k]*=bridge["price_ratio"]*px.adjust.to_numpy()
    result["volume"]*=bridge["vol_ratio"]*px.split.to_numpy()
    if not np.isfinite(result[["open","close","volume"]]).all().all():
        raise ValueError("Bad daily scaling")
    times=result.bin.dt.tz_localize(ET)
    return pd.DataFrame(dict(symbol=bridge["symbol"],timestamp_utc=times.dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
             timestamp_et=times.astype(str).str.replace(" ","T"),trade_date=result.bin.dt.strftime("%Y-%m-%d"),
             bar_start_et=result.bin.dt.strftime("%H:%M:%S"),open=result.open,close=result.close,volume=result.volume))


def save(name,records):
    pd.DataFrame(records).to_csv(DEST/f"{name}.csv",index=False,float_format="%.12f")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(bridge_only=False,wait_seconds=0):
    DEST.mkdir(exist_ok=True,parents=True)
    sizes,bins=schedule()
    raw=pd.concat([read(m) for m in ("2015-12","2016-01")])
    prices,overlap,series,events={},{},{},[]
    for symbol in NAMES:
        a=factors(quotes(symbol),sizes.index)
        series[symbol]=a
        prices[symbol],overlap[symbol]=anchor(raw,symbol,a)
        for day,row in a.loc[a.div_ratio.ne(1.)|a.split.ne(a.split.shift().fillna(a.split.iloc[0]))].iterrows():
            events.append(dict(symbol=symbol,date=day.date(),div_ratio=row.div_ratio,split_units=row.split))
    save("bridge",list(prices.values()))
    save("overlap",list(overlap.values()))
    save("events",events)
    print("Validated 36 price and volume joins",len(events),"adjustment records",flush=True)
    if bridge_only:
        return
    coverage,files,days,errors=[],[],[],[]
    deadline=time.monotonic()+wait_seconds
    pending={2013,2014,2015}
    while pending:
        ready=[year for year in sorted(pending)
               if all((RAW/f"{year}-{m:02}.json").exists() for m in range(1,13))]
        if not ready:
            if time.monotonic()>=deadline:
                raise ValueError(f"Missing completed monthly price files for {pending}")
            time.sleep(2)
            continue
        year=ready[0]
        pending.remove(year)
        raw=pd.concat([read(f"{year}-{m:02}") for m in range(1,13)],ignore_index=True)
        q=raw[raw.bin.isin(bins)].sort_values("bin")
        if raw.loc[~raw.bin.isin(bins),"bin"].dt.strftime("%H:%M").lt("13:00").any():
            raise ValueError("Off-calendar bar")
        expected=sizes[sizes.index.year==year]
        for symbol in NAMES:
            group=q[q.ticker==symbol].reset_index(drop=True)
            action=series[symbol]
            out=align(group,action,prices[symbol])
            n=group.groupby(group.bin.dt.normalize()).size().reindex(expected.index,fill_value=0)
            missing=(expected-n)
            coverage.append(dict(symbol=symbol,year=year,bars=len(out),expected=expected.sum(),
                       sessions=len(expected),full=n.eq(expected).sum(),missing=missing.sum(),
                       missing_last_minute=group["last"].ne(14).sum(),first_late=group["first"].ne(0).sum()))
            days.extend(dict(date=dt,symbol=symbol,expected=expected[dt],observed=n[dt],missing=k)
                         for dt,k in missing.items())
            close=group.groupby(group.bin.dt.normalize()).close.last()
            # Daily quotes use another split basis. Only the relative level matters.
            ratio=close/action.loc[close.index,"split"]/action.loc[close.index,"daily_close"]
            scale=ratio.median()
            discrepancy=(ratio/scale-1).abs()*1e4
            errors.append(dict(symbol=symbol,year=year,daily_ratio=scale,median_bp=discrepancy.median(),
                         p99_bp=discrepancy.quantile(.99),max_bp=discrepancy.max(),
                         max_date=discrepancy.idxmax().date()))
            if discrepancy.quantile(.99)>400:
                raise ValueError(f"Check for split discrepancy {symbol} {year}")
            path=DATA/symbol/f"{year}.csv.gz"
            path.parent.mkdir(exist_ok=True,parents=True)
            out.to_csv(path,index=False,float_format="%.14g",compression={"method":"gzip","mtime":0})
            files.append(dict(path=path.as_posix(),rows=len(out),sha256=digest(path)))
        print(year,"complete",len(q),flush=True)
    dates=pd.DataFrame(days)
    panel=dates.pivot(index="date",columns="symbol",values="missing")
    sectors=[]
    for name,members in SECTORS.items():
        complete=panel[members].eq(0).all(axis=1)
        for year in range(2013,2016):
            part=complete[complete.index.year==year]
            sectors.append(dict(sector=name,year=year,dates=len(part),full=part.sum(),
                  possible_windows=len(part)-4,complete_windows=part.rolling(5).sum().eq(5).sum()))
    save("sectors",sectors)
    save("coverage",coverage)
    save("missing",dates[dates.missing>0])
    save("daily",errors)
    save("files",files)
    source=[CALENDAR,*sorted(ACTIONS.glob("*.json")),*sorted(RAW.glob("*.parquet")),
            *[SIP/s/"2016.csv.gz" for s in NAMES]]
    (DEST/"audit.json").write_text(json.dumps(dict(revision=REV,inputs={k.as_posix():digest(k) for k in source},
               output={r["path"]:r["sha256"] for r in files}),indent=2))
    print(pd.DataFrame(sectors).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--bridge-only",action="store_true")
    parser.add_argument("--wait-seconds",type=int,default=0)
    args=parser.parse_args()
    main(args.bridge_only,args.wait_seconds)
