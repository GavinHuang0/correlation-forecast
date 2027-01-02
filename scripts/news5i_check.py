"""Audit the timing and regime results. Check industry assignment in the strongest secondary rule."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import news5h_check as check
from scripts.news5i_regimes import ROOT, OUT, e, stress, common, csv, alerts, apply_rule


def verify(stem):
    table = pd.read_parquet(OUT/(stem+".parquet"))
    is_rule = stem == "regimes"
    scores = pd.read_csv(ROOT/("regime_scores.csv" if is_rule else "scores.csv"))
    names = list(scores.loc[scores.family.eq("v1"), "model"].unique())
    for target in e.g.frozen.CHOICES:
        p = e.g.panel(target)
        saved = table.loc[table.target.eq(target)].reset_index(drop=True)
        stress.validate(p,saved,names)
        if is_rule:
            on = alerts(p.forecast_date,1 if target.startswith("t1") else 5)
            np.testing.assert_array_equal(on,saved.alert)
            for model in names:
                if "_industry_" in model and model.endswith(("_now","_joint","_lag")):
                    np.testing.assert_array_equal(saved.loc[~on,model],saved.v1[~on])
        start = p.forecast_date.drop_duplicates().iloc[64]
        first = check.active_start(p,start)
        early = p.forecast_date.lt(first)
        if not saved.loc[early,names].eq(saved.v1[early],axis=0).all().all():
            raise ValueError("Warm-up shift")
        for sample, df in scores.loc[scores.target.eq(target)].groupby("sample"):
            prefix = stress.REFIT if sample == "refit_ex_spring" else ""
            use = {"all":p.jump.notna(),"refit_ex_spring":~e.g.spring(p),"active":p.forecast_date.ge(first),
                   "after_march":p.forecast_date.ge("2026-04-01")}[sample]
            data = pd.concat([saved,p[["actual_correlation","actual_fisher_z"]]],axis=1)
            check.loss_check(data,df,names,use,prefix)
    print("Verified",len(scores),"comparisons for",len(names),"designs on",len(table),"forecast rows")


def rotate():
    """Exploratory. Rotate yesterday, both mornings, or current alone, refitting each time."""
    x = pd.read_parquet(OUT/"timing.parquet")
    order = np.arange(len(x)).reshape(-1,5,6)
    sets = json.loads((OUT/"designs.json").read_bytes())
    saved = pd.read_parquet(OUT/"regimes.parquet")
    results = []
    for target in e.g.frozen.CHOICES:
        p,pos,keep = e.target_grid(x,target)
        frame = saved[saved.target.eq(target)].reset_index(drop=True)
        z = p.benchmark_z.to_numpy()
        y = p.actual_fisher_z.to_numpy() - z
        for minutes in (0,60,120):
            src = f"m{minutes}_direct_industry"
            now = x[sets[src]].to_numpy()
            lag = x[sets[src+"_lag"]].to_numpy()
            for omit in [False,True]:
                train, _ = e.monthly_plan(p,keep,omit)
                valid = ~e.g.spring(p) if omit else p.jump.notna()
                prefix = stress.REFIT if omit else ""
                for k in range(5):
                    loc = np.roll(order,k,axis=1).ravel()[pos]
                    past = z + e.correction(lag[loc],y,train)
                    both = z + e.correction(np.hstack([now[loc],lag[loc]]),y,train)
                    mixed = z + e.correction(np.hstack([now[loc],lag[pos]]),y,train)
                    extra = apply_rule(past,both,frame.alert.to_numpy())
                    current = apply_rule(frame[prefix+src+"_prior"].to_numpy(),mixed,frame.alert.to_numpy())
                    if k == 0:
                        np.testing.assert_allclose(past[valid],frame.loc[valid,prefix+src+"_prior"],atol=1e-12,rtol=0)
                        for value in (extra,current):
                            np.testing.assert_allclose(value[valid],frame.loc[valid,prefix+src+"_extra"],atol=1e-12,rtol=0)
                    for scale,conv,actual in (("z",lambda a:a,p.actual_fisher_z),("rho",np.tanh,p.actual_correlation)):
                        def loss(a):
                            return ((conv(a)[valid]-actual[valid])**2).sum()
                        for name,value in (("prior",past),("extra",extra),("current_only",current)):
                            results.append(dict(target=target,minutes=minutes,omit_spring=omit,scale=scale,
                                model=name,positions=k,gain=100*(1-loss(value)/loss(z))))
    csv(ROOT/"industry_rotations.csv",results)


def filing_rotations():
    """Explore every within-industry rotation with yesterday's input held fixed."""
    x = pd.read_parquet(OUT/"timing.parquet")
    sets = json.loads((OUT/"designs.json").read_bytes())
    order = np.arange(len(x)).reshape(-1,5,6)
    saved = pd.read_parquet(OUT/"predictions.parquet")
    results = []
    for target in e.g.frozen.CHOICES:
        p,pos,keep = e.target_grid(x,target)
        frame = saved.loc[saved.target.eq(target)].reset_index(drop=True)
        z = p.benchmark_z.to_numpy()
        y = p.actual_fisher_z.to_numpy()-z
        for omit in [False,True]:
            train,_ = e.monthly_plan(p,keep,omit)
            valid = ~e.g.spring(p) if omit else p.jump.notna()
            prefix = stress.REFIT if omit else ""
            for src in [key for key in sets if "_filing_" in key and not key.endswith(("_wrong","_lag","_joint"))]:
                now = x[sets[src]].to_numpy()
                lag = x[sets[src+"_lag"]].to_numpy()[pos]
                for k in range(6):
                    values = now[np.roll(order,k,axis=2).ravel()[pos]]
                    for suffix,data in [("",values),("_joint",np.hstack([values,lag]))]:
                        pred = z + e.correction(data,y,train)
                        if k < 2:
                            col = prefix+src+suffix+("_wrong" if k else "")
                            np.testing.assert_allclose(pred[valid],frame.loc[valid,col],atol=1e-12,rtol=0)
                        for scale,conv,actual in (("z",lambda a:a,p.actual_fisher_z),("rho",np.tanh,p.actual_correlation)):
                            loss = ((conv(pred)[valid]-actual[valid])**2).sum()
                            ref = ((conv(z)[valid]-actual[valid])**2).sum()
                            results.append(dict(target=target,model=src+suffix,omit_spring=omit,scale=scale,
                                                positions=k,gain=100*(1-loss/ref)))
    csv(ROOT/"filing_rotations.csv",results)


def main():
    for name in ("evaluation","regime","pages"):
        for path,value in json.loads((ROOT/(name+".json")).read_bytes())["files"].items():
            if common.sha256_file(Path(path)) != value:
                raise ValueError("Changed evidence "+path)
    for stem in ("predictions","regimes"):
        verify(stem)
    rotate()
    filing_rotations()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
