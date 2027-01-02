"""Balanced membership checks on the same pre-calibration ridge estimator as 1A."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import expansion_fit as ex, learning_grid as grid, forecast_evidence as ev
from scripts.industry_forecasts import WINDOWS
from scripts.forecast_transfer import INDEX, LABELS, common, csv

DEST = ex.DEST/"sensitivity"
SEED = 81041


def samples():
    """All six pairs of additions repeated ten times and paired randomly across sectors."""
    groups = sorted(json.loads(ex.CONFIG.read_bytes())["sectors"],key=lambda g:g["name"])
    names = [s for g in groups for s in sorted(g["stocks"])+g["add"]]
    options = np.tile(list(combinations(range(6,10),2)),(10,1))
    rng = np.random.default_rng(SEED)
    mask = np.zeros((62,5,10),bool)
    mask[:,:,:6] = True
    mask[-1] = True
    for sector in range(5):
        mask[np.arange(1,61)[:,None],sector,rng.permutation(options)] = True
    return pd.Index(names),mask.reshape(62,50)


def sums(x,y,ids,idx):
    # The 1A implementation accumulates 30 ticker slots in one pass.
    first = grid.moments(x[idx],y[idx],ids[idx])
    rest = grid.moments(x[idx],y[idx],ids[idx]-30)[:20]
    return np.concatenate([first,rest])


def ridge(x,y,ids,a,b,k,mask):
    tr,va = [sums(x,y,ids,idx) for idx in (a,b)]
    pooled = grid.predict(x[k],grid.fit(tr,va,mask)[0])
    separate = np.full_like(pooled,np.nan)
    for g in range(5):
        loc = slice(g*10,(g+1)*10)
        which = ids[k]//10 == g
        beta = grid.fit(tr[loc],va[loc],mask[:,loc])[0]
        separate[:,which] = grid.predict(x[k[which]],beta)
    if not np.isfinite(separate).all():
        raise ValueError("Missing local prediction")
    return {"pooled":pooled,"partial":.75*pooled+.25*separate,"separate":separate}


def losses(p,spec,names,mask):
    ids = names.get_indexer(p.stock)
    if (ids < 0).any():
        raise ValueError("Unmatched company")
    raw,_,cols = ex.ft.matrices(p,spec)["brief"]
    x = raw[cols].to_numpy(float)
    y = raw[spec.response_column].to_numpy(float)
    rho = raw[spec.correlation_column].to_numpy(float)
    start = p.forecast_date
    end = p[spec.target_end_column or "forecast_date"]
    omit = (end.ge("2023-01-24") & start.le("2023-01-31")).to_numpy()
    pieces = []
    sums_by_draw = {}
    for fold in ex.base.FOLDS:
        if fold["name"] not in WINDOWS:
            continue
        tr,va,te = ex.blocks(p,spec,fold,p.stock.isin(names[mask[0]]))
        k = te.to_numpy()
        test = ex.ft.frame(p,spec,te,fold["name"])
        table = {}
        for sample,rule in [("all",np.ones(len(p),bool)),("exclude_open",~omit)]:
            a,b = (idx.to_numpy()[rule[idx]] for idx in (tr,va))
            preds = ridge(x,y,ids,a,b,k,mask)
            for m,pred in preds.items():
                for scale,err in [("z",pred-y[k]),("rho",np.tanh(pred)-rho[k])]:
                    key = (sample,m,scale)
                    sq = err**2
                    sums_by_draw[key] = sums_by_draw.get(key,0.) + sq.sum(1)
                    col = "_".join(key)
                    table[col+"_6"] = sq[0]
                    table[col+"_8"] = sq[1:-1].mean(0)
                    table[col+"_10"] = sq[-1]
        pieces.append(test.join(pd.DataFrame(table,index=te)))
    d = pd.concat(pieces,ignore_index=True).sort_values(INDEX).reset_index(drop=True)
    old = pd.read_parquet(grid.DATA/f"grid/{spec.name}.parquet").sort_values(INDEX).reset_index(drop=True)
    pd.testing.assert_frame_equal(d[INDEX+LABELS],old[INDEX+LABELS])
    for m in grid.MODELS:
        for scale in ("z","rho"):
            np.testing.assert_allclose(d[f"all_{m}_{scale}_6"],old[f"{scale}_in_{m}_all_6"],rtol=0,atol=1e-9)
    return d,sums_by_draw


def main():
    panel = ex.panel()
    names,mask = samples()
    csv(DEST/"assignments.csv",pd.DataFrame(mask.astype(int),columns=names).assign(width=mask.sum(1)//5))
    scores,draws = [],[]
    for spec in ex.ft.core.target_specs():
        d,by_draw = losses(panel,spec,names,mask)
        blocks = tuple(d.groupby("fold").forecast_date.nunique())
        weights = ev.weights(blocks)
        for (sample,m,scale),sse in by_draw.items():
            key = dict(target=spec.name,sample=sample,model=m,scale=scale)
            draw_gain = 100*(1-sse[1:-1]/sse[0])
            draws.extend(dict(key,draw=i,gain=v) for i,v in enumerate(draw_gain,1))
            cols = [f"{sample}_{m}_{scale}_{w}" for w in (6,8,10)]
            daily = d.groupby(["fold","forecast_date"])[cols].sum().to_numpy()
            np.testing.assert_allclose(daily.sum(0),[sse[0],sse[1:-1].mean(),sse[-1]],rtol=1e-12)
            resample = weights@daily
            for j,width in enumerate((8,10),1):
                lo,hi = np.percentile(100*(1-resample[:,j]/resample[:,0]),[2.5,97.5])
                scores.append(dict(key,width=width,gain=100*(1-daily[:,j].sum()/sse[0]),lo=lo,hi=hi,
                        draws_won=int((draw_gain>0).sum()) if width==8 else None))
        print("ridge control reproduced",spec.name,flush=True)
    csv(DEST/"scores.csv",scores)
    csv(DEST/"draws.csv",draws)
    files = [ex.CORE,ex.CONTEXT,ex.CONFIG,ex.ft.PATHS.panel,ex.ft.hist.OUTPUT,
             *(grid.DATA/f"grid/{s.name}.parquet" for s in ex.ft.core.target_specs())]
    common.atomic_json(DEST/"audit.json",dict(seed=SEED,files={f.as_posix():common.sha256_file(f) for f in files}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
