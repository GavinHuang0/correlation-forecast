"""Reconstruct realized market stress, suppressing windows with incomplete bars."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import jump_targets as jump, forecast_transfer as ft

DEST, DATA = ft.ROOT/"adaptation/stress", ft.OUT/"adaptation/stress"


def aftershock(dates, hit, valid, horizon):
    """Age in sessions after last positive outcome. Censor any unknown boundaries."""
    stop = -100
    lag = np.full(len(dates), -1)
    episode = np.full(len(dates), -1)
    count = 0
    for k in range(len(dates)):
        if not valid[k]:
            stop = -100
        elif hit[k]:
            if k > stop + 1:
                count += 1
            stop = k + horizon - 1
            episode[k] = count
        elif k <= stop + 20:
            lag[k] = max(0, k-stop)
            episode[k] = count
    return lag, episode


def outcomes(dates, products, tags, horizon):
    starts = np.arange(5,len(dates)-horizon+1)
    ok = jump.half(dates[starts])==jump.half(dates[starts+horizon-1])
    start = starts[ok]
    past = jump.window(products,start-5,5)
    future = jump.window(products,start,horizon)
    valid = np.isfinite(past+future).all(axis=(1,2))
    out = pd.DataFrame(index=dates, data={"session":np.arange(len(dates))})
    for key,arr in (("past",past),("market",future)):
        out.loc[dates[start[valid]],key] = jump.pair_means(arr[valid],tags)[0]
    out["change"] = out.market-out.past
    out["observed"] = out.change.notna()
    out["jump"] = out.change.ge(.15)
    out["after"],out["episode"] = aftershock(dates,out.jump.to_numpy(),out.observed.to_numpy(),horizon)
    return out.reset_index()


def main():
    hist = jump.hist
    price,cfg = hist.price,hist.target
    groups = price.load_sectors(cfg.DEFAULT_CONFIG)
    sectors = {s:g.name for g in groups for s in g.stocks}
    symbols = sorted(sectors)
    records = [r for r in price.load_calendar_records(cfg.DEFAULT_CALENDAR) if r[0]>="2019-12-01"]
    dates,stamps,counts = hist.schedule(records)
    if len(symbols)!=30 or dates[-1]!=jump.LIMIT:
        raise ValueError("Unexpected historical grid")
    snap = price.snapshot_completed_chunks(cfg.DEFAULT_REGULAR_DIR, symbols, verify_hashes=True,
                                          build_calendar_path=cfg.DEFAULT_CALENDAR)
    chunks = {s:[c for c in snap[s] if c.csv_path.name[:4]>="2019"] for s in symbols}
    values = []
    gaps = []
    for s in symbols:
        bars = price.read_symbol_bars(chunks[s],s,end=dates[-1].date())
        x = bars.set_index("timestamp_utc").reindex(stamps)
        first = np.r_[0,np.cumsum(counts)[:-1]]
        changes = np.diff(np.log(x.close.to_numpy()),prepend=0.)
        changes[first] = np.log(x.close.to_numpy()[first]/x.open.to_numpy()[first])
        missing = x[["open","close"]].isna().any(axis=1).to_numpy()
        changes[missing] = np.nan
        for dt,n in zip(dates,np.add.reduceat(missing,first)):
            if n:
                gaps.append(dict(stock=s,date=dt,missing=n))
        values.append(changes)
    products = np.stack([part.T@part for part in np.split(np.column_stack(values),np.cumsum(counts)[:-1])])
    var = "target_etf_t1_stock_realized_variance"
    ref = pd.read_parquet(ft.hist.DENSE,columns=["forecast_date","stock",var]).pivot(
        index="forecast_date",columns="stock",values=var).loc[dates,symbols].to_numpy()
    diag = np.diagonal(products,axis1=1,axis2=2)
    seen = np.isfinite(ref)
    np.testing.assert_allclose(diag[seen],ref[seen],atol=1e-13,rtol=1e-9)
    ft.csv(DEST/"gaps.csv",gaps)
    files = [ft.hist.DENSE,cfg.DEFAULT_CONFIG,cfg.DEFAULT_CALENDAR,DEST/"gaps.csv"]
    for h in [1,5]:
        out = outcomes(dates,products,[sectors[s] for s in symbols],h)
        path = DATA/f"market{h}.parquet"
        earlier = jump.OUTPUT/f"market{h}.parquet"
        old = pd.read_parquet(earlier)
        new = out.set_index("forecast_date").loc[old.forecast_date]
        np.testing.assert_allclose(new.change,old.change,atol=1e-12,rtol=0)
        ft.common.atomic_parquet(path,out)
        files.extend([path,earlier])
        print(h,len(out),out.observed.sum(),out.jump.sum(),len(gaps))
    ft.common.atomic_json(DEST/"market.json",dict(
        files={f.as_posix():ft.common.sha256_file(f) for f in files},
        bars={c.csv_path.as_posix():c.csv_sha256 for group in chunks.values() for c in group}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
