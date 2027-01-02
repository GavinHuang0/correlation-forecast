"""Re-estimate the current earnings and error corrections for each training window."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import industry_forecasts as ind
from scripts.learning_grid import AGE, MODELS, DATA, DEST, ft


def replay(t,states,flags):
    path = DATA/f"native/{t}.parquet"
    df,x = ind.cal.features(t)
    raw = ind.cal._align(df,pd.read_parquet(path),[m+"_"+year for year in AGE for m in ("pooled","separate")])
    for year in AGE:
        raw["partial_"+year] = .75*raw["pooled_"+year]+.25*raw["separate_"+year]
    adjusted,_ = ind.calibrate(t,df,x,raw,states)
    p = ind.profile.baseline(t)
    mask = df.fold.isin(ind.cal.TEST)
    if not p[ft.INDEX].equals(df.loc[mask,ft.INDEX].reset_index(drop=True)):
        raise ValueError("Calendar misalignment")
    days = ind.market_days(ind.cal.HORIZONS[t])
    ctx = days.set_index("forecast_date")[["vix","vix_change","market_move","market_abs"]]
    work = p.join(ctx.rename(columns={"vix_change":"vix_jump"}),on="forecast_date",validate="m:1")
    sessions = ind.cal.cal.sessions()
    out = p[ind.META].join(raw[mask].reset_index(drop=True).add_prefix("base_"))
    for m in raw:
        base = adjusted[m].where(~p.extended,p.baseline)
        out[m] = ind.downstream(t,work.assign(baseline=base),sessions,flags,days)
    out = out[out.fold.isin(ind.WINDOWS)].reset_index(drop=True)
    prior = pd.read_parquet(ind.DATA/f"{t}.parquet")
    pd.testing.assert_frame_equal(out[ind.META],prior[ind.META])
    out[["scorecard","industry","jump","session"]] = prior[["pooled","partial","jump","session"]]
    if not out.loc[out.extended,raw.columns].eq(out.scorecard[out.extended],axis=0).all().all():
        raise ValueError("Earnings protection broken")
    if t.startswith("t2"):
        for name in MODELS:
            np.testing.assert_allclose(out[name+"_all"],prior[name],atol=1e-10,rtol=0)
    if not np.isfinite(out[raw.columns]).all().all():
        raise ValueError("Nonfinite predictions")
    output = DATA/f"final/{t}.parquet"
    ft.common.atomic_parquet(output,out)
    print(t,len(out),int(out.extended.sum()),flush=True)
    return [path,ind.DATA/f"{t}.parquet",output]


def main():
    flags,states = ind.gap_flags(), ind.adaptive.market()
    files = []
    for target in ind.TARGETS:
        files.extend(replay(target,states,flags))
    ft.common.atomic_json(DEST/"final_inputs.json",{p.as_posix():ft.common.sha256_file(p) for p in files})


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
