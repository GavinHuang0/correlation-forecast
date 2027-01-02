"""How much is industry membership worth relative to mixing in unrelated local fits?"""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_evidence as ev
from scripts import industry_forecasts as core
from scripts.industry_forecasts import DATA, DEST, TARGETS, DATE, WINDOWS, INDEX, LABELS, common, csv, cal

SEEDS = (101,202,303)


def compare(target,states,flags):
    df,x = cal.features(target)
    raw = cal._align(df,pd.read_parquet(DATA/f"placebo/{target}.parquet"),[f"mix{s}" for s in SEEDS])
    pool = cal._align(df,core.adaptive.stage2.benchmark(target),["anchor"]).anchor
    for seed in SEEDS:
        raw[f"quarter{seed}"] = pool+.25*(raw[f"mix{seed}"]-pool)
    fitted,_ = core.calibrate(target,df,x,raw,states)
    p = core.profile.baseline(target)
    if not df.loc[df.fold.isin(cal.TEST),INDEX].reset_index(drop=True).equals(p[INDEX]):
        raise ValueError("Changed control calendar")
    days = core.market_days(cal.HORIZONS[target])
    context = days.set_index(DATE)[["vix","vix_change","market_move","market_abs"]]
    work = p.join(context.rename(columns={"vix_change":"vix_jump"}),on=DATE,validate="m:1")
    out = p[[*INDEX,*LABELS,"target","extended"]].copy()
    for m in raw:
        base = fitted[m].where(~p.extended,p.baseline)
        out[m] = core.downstream(target,work.assign(baseline=base),cal.cal.sessions(),flags,days)
    out = out[out.fold.isin(WINDOWS)].reset_index(drop=True)
    reference = pd.read_parquet(DATA/f"{target}.parquet")
    if not out[INDEX].equals(reference[INDEX]):
        raise ValueError("Unmatched scorecard dates")
    np.testing.assert_allclose(out[LABELS],reference[LABELS],rtol=0,atol=1e-12)
    out[["pooled","partial","separate"]] = reference[["pooled","partial","separate"]]
    if not out.loc[out.extended,raw.columns].eq(out.pooled[out.extended],axis=0).all().all():
        raise ValueError("Control moved a protected forecast")
    return out


def scores(d):
    rows = []
    sizes = tuple(d.groupby("fold")[DATE].nunique())
    boot = ev.weights(sizes)
    for name,prefix in (("partial","quarter"),("separate","mix")):
        cols = [f"{prefix}{s}" for s in SEEDS]
        for scale in ("z","rho"):
            values = d[["pooled",name,*cols]]
            err = values.sub(d.actual_fisher_z,axis=0) if scale=="z" else np.tanh(values).sub(d.actual_correlation,axis=0)
            daily = err.pow(2).groupby(d[DATE]).sum()
            daily["average_loss"] = daily[cols].mean(axis=1)
            for col in [*cols,"average_loss"]:
                point,base,control = (daily[k].sum() for k in (name,"pooled",col))
                low,high = np.percentile(100*(1-(boot@daily[name].to_numpy())/(boot@daily[col].to_numpy())),[2.5,97.5])
                rows.append(dict(target=d.target.iat[0],model=name,control=col,scale=scale,
                             true_vs_pooled=100*(1-point/base),control_vs_pooled=100*(1-control/base),
                             true_vs_control=100*(1-point/control),lo=low,hi=high))
    return pd.DataFrame(rows)


def run():
    states,flags = core.adaptive.market(),core.gap_flags()
    results, paths = [], []
    for t in TARGETS:
        d = compare(t,states,flags)
        results.append(scores(d))
        out = DATA/f"controls/{t}.parquet"
        common.atomic_parquet(out,d)
        paths.extend([out,DATA/f"{t}.parquet",DATA/f"placebo/{t}.parquet"])
    full = pd.concat(results,ignore_index=True)
    csv(DEST/"control_scores.csv",full)
    common.atomic_json(DEST/"controls.json",{p.as_posix():common.sha256_file(p) for p in paths})
    print(full.query("control=='average_loss' and scale=='z'").round(3).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
