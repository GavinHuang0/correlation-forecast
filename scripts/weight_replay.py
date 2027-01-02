"""Prior-error calibration for case-weighted, similarity and joint-history forecasts."""
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import industry_forecasts as ind
from scripts.weight_fit import DEST, DATA, ex, MODELS, CASES, SIM, col, common, csv
from scripts.forecast_transfer import INDEX


def run_one(mode,t,states,flags):
    path = DATA/mode/f"base/{t}.parquet"
    fresh = pd.read_parquet(path)
    earlier = ex.DATA/f"final/{t}.parquet"
    control = pd.read_parquet(earlier)
    if mode=="uniform":
        names = [col(m,k) for m in MODELS for k in CASES]
    elif mode=="similarity":
        names = [col(m,k) for m in MODELS for k in SIM]
    elif mode=="branch":
        names = [c for c in fresh if c.startswith("partial_")]
        if len(names)!=8:
            raise ValueError("Incomplete branch comparison")
    else:
        names = [c for c in fresh if c.startswith(tuple(m+"_" for m in MODELS))]
        if not names or len(names)%3:
            raise ValueError("Missing history fits")
    d,x = ind.cal.features(t)
    raw = ind.cal._align(d,fresh,names)
    adjusted,log = ind.calibrate(t,d,x,raw,states)
    p = ind.profile.baseline(t)
    mask = d.fold.isin(ind.cal.TEST)
    pd.testing.assert_frame_equal(p[INDEX],d.loc[mask,INDEX].reset_index(drop=True))
    days = ind.market_days(ind.cal.HORIZONS[t])
    ctx = days.set_index("forecast_date")[["vix","vix_change","market_move","market_abs"]]
    work = p.join(ctx.rename(columns={"vix_change":"vix_jump"}),on="forecast_date",validate="m:1")
    sessions = ind.cal.cal.sessions()
    out = p[ind.META].join(raw.loc[mask].reset_index(drop=True).add_prefix("base_"))
    for name in names:
        candidate = adjusted[name].where(~p.extended,p.baseline)
        out[name] = ind.downstream(t,work.assign(baseline=candidate),sessions,flags,days)
    out = out.loc[out.fold.isin(ind.WINDOWS)].reset_index(drop=True)
    pd.testing.assert_frame_equal(out[ind.META],control[ind.META])
    out[["jump","session"]] = control[["jump","session"]]
    if mode=="uniform":
        for r,k in (("w0","6"),("w100","10"),("fix100","10fixed")):
            for m in MODELS:
                for prefix in ("","base_"):
                    np.testing.assert_allclose(out[prefix+col(m,r)],control[prefix+col(m,k)],rtol=0,atol=1e-10)
    if not out.loc[out.extended,names].eq(control.loc[out.extended,"partial_6"],axis=0).all().all():
        raise ValueError("Changed earnings protection")
    if not np.isfinite(out[names]).all().all() or out.end_date.max()>pd.Timestamp("2026-06-30"):
        raise ValueError("Forecast outside the experiment")
    output = DATA/mode/f"final/{t}.parquet"
    common.atomic_parquet(output,out)
    csv(DEST/mode/f"final/{t}.csv",log)
    print(mode,t,len(out),len(names),int(out.extended.sum()),"protected",flush=True)
    return [path,earlier,output]


def run(mode):
    flags,states = ind.gap_flags(),ind.adaptive.market()
    files = []
    for t in ind.TARGETS:
        files.extend(run_one(mode,t,states,flags))
    common.atomic_json(DEST/mode/"final/audit.json",dict(files={p.as_posix():common.sha256_file(p) for p in files}))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["uniform","similarity","history"])
    with threadpool_limits(limits=1):
        run(parser.parse_args().mode)
