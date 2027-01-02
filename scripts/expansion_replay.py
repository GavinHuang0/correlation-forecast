"""Apply the original prior-only adjustments to each expansion fit on the original 30."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import industry_forecasts as ind
from scripts.expansion_fit import DATA, DEST, FITS, VARIANTS, ft


def forecasts(t,states,flags):
    path = DATA/"base"/f"{t}.parquet"
    prior = ft.OUT/f"learning/final/{t}.parquet"
    d,x = ind.cal.features(t)
    raw = ind.cal._align(d,pd.read_parquet(path),FITS)
    for v in VARIANTS:
        raw["partial_"+v] = .75*raw["pooled_"+v] + .25*raw["separate_"+v]
    adjusted, log = ind.calibrate(t,d,x,raw,states)
    p = ind.profile.baseline(t)
    mask = d.fold.isin(ind.cal.TEST)
    if not p[ft.INDEX].equals(d.loc[mask,ft.INDEX].reset_index(drop=True)):
        raise ValueError("Calendar mismatch")
    days = ind.market_days(ind.cal.HORIZONS[t])
    ctx = days.set_index("forecast_date")[["vix","vix_change","market_move","market_abs"]]
    work = p.join(ctx.rename(columns={"vix_change":"vix_jump"}),on="forecast_date",validate="m:1")
    sessions = ind.cal.cal.sessions()
    out = p[ind.META].join(raw.loc[mask].reset_index(drop=True).add_prefix("base_"))
    for m in raw:
        candidate = adjusted[m].where(~p.extended,p.baseline)
        out[m] = ind.downstream(t,work.assign(baseline=candidate),sessions,flags,days)
    out = out.loc[out.fold.isin(ind.WINDOWS)].reset_index(drop=True)
    old = pd.read_parquet(prior)
    pd.testing.assert_frame_equal(out[ind.META],old[ind.META])
    out[["jump","session"]] = old[["jump","session"]]
    for m in ("pooled","partial","separate"):
        for prefix in ("base_",""):
            np.testing.assert_allclose(out[prefix+m+"_6"],old[prefix+m+"_all"],atol=1e-10,rtol=0)
    if not out.loc[out.extended,raw.columns].eq(old.scorecard[out.extended],axis=0).all().all():
        raise ValueError("Changed protected earnings forecast")
    if not np.isfinite(out[raw.columns]).all().all():
        raise ValueError("Non-finite forecast")
    output = DATA/"final"/f"{t}.parquet"
    ft.common.atomic_parquet(output,out)
    ft.csv(DEST/f"final/{t}.csv",log)
    print(t,len(out),out.extended.sum(),"protected",flush=True)
    return [path,prior,output]


def main():
    flags,states = ind.gap_flags(),ind.adaptive.market()
    files = []
    for t in ind.TARGETS:
        files.extend(forecasts(t,states,flags))
    ft.common.atomic_json(DEST/"final/audit.json",dict(files={p.as_posix():ft.common.sha256_file(p) for p in files}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
