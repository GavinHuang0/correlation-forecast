"""Long lag-only market information set and realized 435-pair jump outcomes."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import jump_targets as jt
from scripts.extend_core import CALENDAR, PRICES
from scripts.build_additional_quant_features import DEFAULT_OFFICIAL_DIR

ROOT=jt.ROOT/"shocks/detection"
OUT=jt.OUT/"shocks/detection"
DATE=jt.DATE
FRED=[d/"fred_market_series.csv" for d in (PRICES.parent/"context/official",DEFAULT_OFFICIAL_DIR)]


def returns(chunks, stamps, counts):
    z=pd.concat([pd.read_csv(c,usecols=["timestamp_utc","open","close"]) for c in chunks])
    z.index=pd.to_datetime(z.timestamp_utc,utc=True)
    z=z.reindex(stamps)
    x=np.diff(np.log(z.close),prepend=0.)
    idx=np.r_[0, np.cumsum(counts)[:-1]]
    x[idx]=np.log(z.close.to_numpy()[idx]/z.open.to_numpy()[idx])
    x[z[["open","close"]].isna().any(axis=1)]=np.nan
    return x


def moments(products, tags, n):
    """Returns a panel aligned to the first calendar session of each n-day window."""
    starts=np.arange(len(products)-n+1)
    vals=jt.window(products,starts,n)
    ok=np.isfinite(vals).all(axis=(1,2))
    out=np.full(len(products), np.nan)
    out[starts[ok]]=jt.pair_means(vals[ok], tags)[0]
    return out


def build():
    price,cfg=jt.hist.price,jt.hist.target
    sectors={s:g.name for g in price.load_sectors(cfg.DEFAULT_CONFIG) for s in g.stocks}
    symbols=sorted(sectors)
    if len(symbols)!=30:
        raise ValueError("Wrong number of stocks")
    dates, stamps, counts=jt.hist.schedule(price.load_calendar_records(CALENDAR))
    hashes=price.snapshot_completed_chunks(cfg.DEFAULT_REGULAR_DIR,symbols,verify_hashes=True,
                                            build_calendar_path=CALENDAR)
    files=[cfg.DEFAULT_CONFIG,CALENDAR,*FRED]
    values=[]
    for s in symbols:
        early=[PRICES/s/f"{y}.csv.gz" for y in range(2013,2016)]
        paths=early+[chunk.csv_path for chunk in hashes[s]]
        files.extend(paths)
        values.append(returns(paths,stamps,counts))
    r=np.column_stack(values)
    byday=np.split(r,np.cumsum(counts)[:-1])
    products=np.stack([w.T@w for w in byday])
    tags=[sectors[s] for s in symbols]
    vix=pd.concat([pd.read_csv(p,parse_dates=["date"]) for p in FRED])
    vix=vix.loc[vix.series_id.eq("VIXCLS")].set_index("date").value.reindex(dates).ffill()
    d=pd.DataFrame(index=dates)
    for n in (1,5,21):
        d[f"actual{n}"]=moments(products,tags,n)
        d[f"prior{n}"]=d[f"actual{n}"].shift(n)
    d["market_move"]=pd.Series([w.sum(axis=0).mean() for w in byday],index=dates).shift(1)
    d["market_abs"]=d.market_move.abs()
    d["vix"]=np.log(vix.shift(1))
    d["vix_change"]=vix.diff().shift(1)
    rv=pd.Series(np.median(np.diagonal(products,axis1=1,axis2=2),axis=1),index=dates)
    d["relative_vol"]=.5*np.log(rv.rolling(5).mean().shift(1)/rv.rolling(21).mean().shift(1))
    out=d[jt.PRICE].copy()
    for h in [1,5]:
        out[f"actual{h}"]=d[f"actual{h}"]
        f=jt.OUTPUT/f"market{h}.parquet"
        files.append(f)
        earlier=pd.read_parquet(f).set_index(DATE)
        check=out.loc[earlier.index,jt.PRICE+[f"actual{h}"]]
        diffs=check.to_numpy()-earlier[jt.PRICE+["actual"]].to_numpy()
        print(h,dict(zip(check.columns,np.abs(diffs).max(axis=0))))
        np.testing.assert_allclose(diffs,0.,atol=1e-9,rtol=0.)
    path=OUT/"history.parquet"
    jt.common.atomic_parquet(path,out.reset_index())
    files.append(path)
    jt.common.atomic_json(ROOT/"history.json",dict(sessions=len(d),stocks=symbols,missing=int(d.actual1.isna().sum()),
                            files={p.as_posix():jt.common.sha256_file(p) for p in files}))
    print(len(d),d[jt.PRICE].dropna().shape)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        build()
