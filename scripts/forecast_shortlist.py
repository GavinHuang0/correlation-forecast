"""Matched comparisons of saved research forecasts through 2C. No model fitting."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_evidence as ev
from scripts.shock_reference import STORE, HISTORY, TARGETS, META, csv

OPTIONS = {
    "adaptation/final": ("tuned","match_online63","match_online252","smooth_online252","smooth",
                         "online63","joint_split"),
    "shocks/adjust": ("combined","path_local"),
    "shocks/checks": ("both","prior_only","fixed25","fixed50"),
}


def compare(target):
    ref = pd.read_parquet(STORE/f"industry/{target}.parquet")
    p = ref[META+["registered","pooled"]].copy()
    p["benchmark"] = ref["partial_local" if target.startswith("t1") else "partial"]
    paths = {"pooled":"industry","benchmark":"industry"}
    for group,keys in OPTIONS.items():
        forecasts = pd.read_parquet(STORE/f"{group}/{target}.parquet")
        pd.testing.assert_frame_equal(p[META],forecasts[META],check_exact=True)
        for key in keys:
            if key=="tuned":
                np.testing.assert_allclose(p.benchmark,forecasts[key],atol=1e-10,rtol=0)
                continue
            if key in p:
                raise ValueError(key)
            p[key] = forecasts[key]
            paths[key] = group
    if not p.loc[p.extended,list(paths)].eq(p.loc[p.extended,"benchmark"],axis=0).all().all():
        raise ValueError("Changed earnings forecast")
    menu = {ref:[(name,ref) for name in paths if name!=ref] for ref in ("registered","benchmark")}
    scores,_ = ev.evaluate(p,menu,"shortlist")
    scores["archive"] = scores.model.map(paths)
    for part,mask in {"jump":p.jump,"nonjump":~p.jump,"omit_2025H1":p.fold.ne("fold_11")}.items():
        q = p.loc[mask]
        pred = q[["registered",*paths]]
        for scale,x,y in [("z",pred,q.actual_fisher_z),("rho",np.tanh(pred),q.actual_correlation)]:
            loss = x.sub(y,axis=0).pow(2).mean()
            select = scores.scale==scale
            scores.loc[select,part] = 100*(1-scores.loc[select,"model"].map(loss)/
                                          scores.loc[select,"reference"].map(loss))
    return scores


if __name__=="__main__":
    with threadpool_limits(limits=1):
        rows = pd.concat([compare(t) for t in TARGETS],ignore_index=True)
    csv(HISTORY/"scorecard/through_2c.csv",rows)
    print(len(rows),"paired rows")
