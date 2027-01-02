"""Audit the adjusted bars against the saved unadjusted study data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.extend_prices import DATA,DEST,RAW,NAMES,ET,JOIN,LAST,schedule,digest,save
from scripts.extend_prices_fetch import MONTHS


def main():
    audit=json.loads((DEST/"audit.json").read_bytes())
    for path,h in {**audit["inputs"],**audit["output"]}.items():
        if h!=digest(Path(path)):
            raise ValueError(f"Archive changed {path}")
    if len(audit["output"])!=108:
        raise ValueError("Expected 36 files per year")
    sizes,bins=schedule()
    dates=sizes.loc[:LAST].index
    raw=pd.concat([pd.read_parquet(RAW/f"{m}.parquet") for m in MONTHS if m<"2016-01"])
    raw=raw[raw.bin.isin(bins)].sort_values("bin")
    bridge=pd.read_csv(DEST/"bridge.csv").set_index("symbol")
    events=pd.read_csv(DEST/"events.csv",parse_dates=["date"])
    rows=[]
    for s in NAMES:
        d=raw[raw.ticker==s].set_index("bin")
        y=pd.concat([pd.read_csv(DATA/s/f"{n}.csv.gz") for n in (2013,2014,2015)],ignore_index=True)
        if not y.symbol.eq(s).all():
            raise ValueError("Bad symbol")
        utc=pd.to_datetime(y.timestamp_utc,utc=True)
        loc=utc.dt.tz_convert(ET).dt.tz_localize(None)
        np.testing.assert_array_equal(loc,d.index)
        np.testing.assert_array_equal(loc.dt.strftime("%Y-%m-%d"),y.trade_date)
        np.testing.assert_array_equal(loc.dt.strftime("%H:%M:%S"),y.bar_start_et)
        np.testing.assert_array_equal(utc,pd.to_datetime(y.timestamp_et,utc=True))
        y=y.set_index(loc)
        change=np.log(y.close/d.close)
        np.testing.assert_allclose(change,np.log(y.open/d.open),rtol=0,atol=1e-11)
        per_day=change.groupby(change.index.normalize())
        np.testing.assert_allclose(per_day.max(),per_day.min(),rtol=0,atol=1e-11)
        # Validate all intraday price ratios without recomputing the factor builder.
        first=d.index.normalize()
        r=np.log(y.close/y.close.shift()).where(pd.Series(first,index=first).diff().eq(pd.Timedelta(0)).to_numpy(),
                                               np.log(y.close/y.open))
        f=events[events.symbol==s]
        split_dates=set(f.loc[f.date<=JOIN,"date"])
        changes=per_day.first().diff().abs()
        if not set(changes[changes>1e-7].index).issubset(split_dates):
            raise ValueError(f"Unexpected adjustment jump {s}")
        daily=y.groupby(first).agg({"open":"first","close":"last"}).reindex(dates)
        overnight=np.log(daily.open/daily.close.shift())
        b=bridge.loc[s]
        gap=np.log(b.alpaca_open/daily.close.loc[LAST])
        np.testing.assert_allclose(gap,np.log(b.raw_open/b.raw_close*b.div_ratio),atol=1e-10,rtol=0)
        units=(y.volume/d.volume).dropna()
        np.testing.assert_allclose(units,units.round(0),atol=1e-8,rtol=0)
        rows.append(dict(symbol=s,bars=len(y),max_intraday_abs=r.abs().max(),max_intraday_bin=r.abs().idxmax(),
              max_overnight_abs=overnight.abs().max(),overnight_date=overnight.abs().idxmax(),bridge=gap,
              max_units=units.max(),min_units=units.min()))
    if sum(x["bars"] for x in rows)!=len(raw):
        raise ValueError("Different count")
    save("checks",rows)
    print("Verified",len(rows),"symbols",len(raw),"bars",len(audit["inputs"]),"input hashes",len(audit["output"]),"output hashes")


if __name__=="__main__":
    main()
