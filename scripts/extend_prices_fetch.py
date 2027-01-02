"""Extract private 2013–2015 study bars and a January 2016 control, from pinned public data."""
import json
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from scripts.adapt_pilot_fetch import PublicMonth, REV, ET

DATA = Path("outputs/forecast_transfer/extension/prices")
DEST = Path("experiments/forecast_transfer/extension/prices")
RAW = DATA/"raw"
UNIVERSE = json.loads(Path("config/price_universe.json").read_bytes())
SECTORS = {s["name"]:[*s["stocks"],s["benchmark"]] for s in UNIVERSE["sectors"]}
NAMES = [*sum(SECTORS.values(),[]),*UNIVERSE["controls"]]
MONTHS = ["2016-01", "2015-12", *pd.period_range("2013-01","2015-11",freq="M").astype(str)]
LIMIT = 270_000_000  # charged bytes per month, including retries
assert len(NAMES)==len(set(NAMES))==36


def aggregate(d):
    d=d.set_index("timestamp").tz_convert(ET).between_time("09:30","16:00",inclusive="left")
    d.index=d.index.tz_localize(None)
    d=d.sort_index()
    if d.reset_index().duplicated(["ticker","timestamp"]).any() or not d.index.equals(d.index.floor("min")):
        raise ValueError("Invalid minute key")
    cols=["open","close","volume"]
    if not np.isfinite(d[cols]).all().all() or not (d[["open","close"]]>0).all().all() or (d.volume<0).any():
        raise ValueError("Invalid price or volume")
    d["minute"]=d.index.minute%15
    d["bin"]=d.index.floor("15min")
    return d.groupby(["ticker","bin"],as_index=False).agg(
        open=("open","first"),close=("close","last"),volume=("volume","sum"),
        minutes=("open","size"),first=("minute","first"),last=("minute","last"))


def fetch(pool,month,started):
    info=RAW/f"{month}.json"
    dest=RAW/f"{month}.parquet"
    if info.exists() and dest.exists():
        rec=json.loads(info.read_bytes())
        if rec["revision"]!=REV or rec["tickers"]!=36 or rec["bytes"]>LIMIT:
            raise ValueError("Unexpected cache state")
        return rec
    x=PublicMonth(month,LIMIT)
    def select(i):
        c=x.read(i,["ticker"])["ticker"]
        ix=np.flatnonzero(pc.is_in(c,value_set=pa.array(NAMES)).to_numpy())
        return i,ix,c.take(ix).to_numpy()
    hits={i:(ix,v) for i,ix,v in pool.map(select,range(x.meta.num_row_groups)) if len(ix)}
    jobs=[(i,ix,c) for i,(ix,_) in hits.items() for c in (["timestamp","open"],["close","volume"])]
    size=sum(x.span(i,c)[1] for i,_,c in jobs)
    if size+x.received>LIMIT:
        raise ValueError(f"Transfer would exceed monthly cap {month} {size}")
    print(month,len(hits),"groups",size,"estimated bytes",round(time.monotonic()-started),"s",flush=True)
    parts={i:[pd.Series(v,name="ticker")] for i,(_,v) in hits.items()}
    for i,frame in pool.map(x.extract,jobs):
        parts[i].append(frame)
    d=aggregate(pd.concat([pd.concat(v,axis=1) for v in parts.values()],ignore_index=True))
    if set(d.ticker)!=set(NAMES) or not d.bin.dt.strftime("%Y-%m").eq(month).all():
        raise ValueError(f"Missing ticker or bad date in {month}")
    d.to_parquet(dest,index=False)
    rec=dict(month=month,bytes=x.received,groups=len(hits),bars=len(d),tickers=d.ticker.nunique(),revision=REV)
    info.write_text(json.dumps(rec))
    print(month,len(d),"bars",x.received,"charged bytes",round(time.monotonic()-started),"s",flush=True)
    return rec


def main(year=None,half=None):
    RAW.mkdir(exist_ok=True,parents=True)
    DEST.mkdir(exist_ok=True,parents=True)
    stamp=time.monotonic()
    with ThreadPoolExecutor(max_workers=10 if half else 15) as pool, ThreadPoolExecutor(max_workers=2) as driver:
        months=MONTHS if year is None else [m for m in reversed(MONTHS) if m.startswith(year)]
        if half:
            if year is None:
                raise ValueError("Select a single year to specify a half")
            months=[m for m in months if (int(m[-2:])>6)==(half=="2")]
        jobs = [driver.submit(fetch,pool,m,stamp) for m in months]
        transfer=pd.DataFrame([j.result() for j in jobs])
    if year is None:
        transfer.sort_values("month").to_csv(DEST/"transfer.csv",index=False)
    print("Complete",transfer.bytes.sum(),"bytes",round(time.monotonic()-stamp),"seconds",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--year",choices=["2013","2014","2015"])
    parser.add_argument("--half",choices=["1","2"])
    args=parser.parse_args()
    main(args.year,args.half)
