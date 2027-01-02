"""Train the relative-weight curves and the similarity benchmarks on unchanged test rows."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import expansion_fit as ex, weight_estimator as est
from scripts.forecast_transfer import ROOT,OUT,INDEX,LABELS,csv,common

DEST, DATA = ROOT/"weighting",OUT/"weighting"
GRID = {"w0":0., "w25":.25, "w50":.5, "w75":.75, "w100":1.}
FIXED = ("fix25","fix50","fix75","fix100")
SIM = ("near","rank")
MODELS = ("pooled","partial","separate")
CASES = tuple(GRID)+FIXED+("chosen",)
def col(m,k):
    return m+"_"+k


def mix(v):
    return .75*v["pooled"]+.25*v["separate"]


def select(valid,y):
    """Choose on earlier validation errors of the original 30 stocks only."""
    if not np.isfinite(y).all() or not len(y):
        raise ValueError("Invalid validation labels")
    loss = {k:float(np.mean((v-y)**2)) for k,v in valid.items()}
    if not np.isfinite(list(loss.values())).all():
        raise ValueError("Missing validation forecast")
    return min(loss,key=loss.get),loss


def rules(p,spec,tr,original,mode):
    if mode=="uniform":
        return {k:np.where(original,1.,w) for k,w in GRID.items()},[]
    from scripts.weight_similarity import rules as similar
    weights,records = similar(p,spec,tr,original)
    out = {}
    for k in SIM:
        w = p.stock.map(weights[k]).where(~original,1.).to_numpy(float)
        if not np.isfinite(w).all() or w.min()<0 or w.max()>1:
            raise ValueError("Invalid similarity map")
        out[k] = w
    return out,records


def estimate(data,cols,y,short,a,b,k,w,original,settings):
    tr,va = a[w[a]>0],b[w[b]>0]
    u,v = w[tr],w[va]
    if not np.all(u[original[tr]]==1.) or not np.all(v[original[va]]==1.):
        raise ValueError("Original weight changed")
    train,valid,test = data.loc[tr],data.loc[va],data.loc[k,cols]
    pred,point,meta,frozen = est.fit(train,valid,test,cols,y,u,v,short,settings)
    return pred[original[va]],point,dict(meta,train_rows=len(tr),valid_rows=len(va),
                     train_weight=u.sum(),valid_weight=v.sum(),original_train=original[tr].sum(),
                     original_valid=original[va].sum()),frozen


def run_target(p,spec,pool,mode):
    t = spec.name
    matrix,cols = ex.matrix(p,spec)
    y,end = spec.response_column,spec.target_end_column or "forecast_date"
    isold = p.stock.isin(ex.designs()["6"])
    original = isold.to_numpy()
    stored = ex.DEST/f"control/{t}.json"
    params = json.loads(stored.read_bytes())
    base_ref = ex.DATA/f"base/{t}.parquet"
    ref = pd.read_parquet(base_ref)
    outdir = DEST/mode
    parts,log,choices,similarity = [],[],[],[]
    for fold in ex.base.FOLDS:
        name = fold["name"]
        tr,va,te = ex.blocks(p,spec,fold,isold)
        vals = va[original[va]]
        if not original[te].all() or set(p.loc[vals,"stock"])!=ex.designs()["6"]:
            raise ValueError("Changed evaluation membership")
        out = ex.ft.frame(p,spec,te,name)
        maps,records = rules(p,spec,tr,isold,mode)
        similarity.extend(dict(item,fold=name,target=t) for item in records)
        validation = pd.DataFrame(index=vals,columns=[col(m,r) for r in maps for m in ex.MODELS],dtype=float)
        groups = [("pooled",tr,va,te),*ex.base.local_blocks(p,tr,va,te,end)]
        jobs = []
        for sector,a,b,k in groups:
            for r,weights in maps.items():
                hold = params[name][sector] if mode=="uniform" and r!="w0" else None
                job = pool.submit(estimate,matrix,cols,y,t.startswith("t1"),a,b,k,weights,original,hold)
                jobs.append((sector,a,b,k,r,job))
        for sector,a,b,k,r,job in jobs:
            vpred,test,meta,fixed = job.result()
            m = "pooled" if sector=="pooled" else "separate"
            validation.loc[b[original[b]],col(m,r)] = vpred
            out.loc[k,col(m,r)] = test
            if fixed is not None:
                out.loc[k,col(m,"fix"+r[1:])] = fixed
            log.append(dict(target=t,fold=name,sector=sector,rule=r,
                            last_train=p.loc[a,end].max(),first_validation=p.forecast_date[b].min(),
                            last_validation=p.loc[b,end].max(),first_test=p.forecast_date[k].min(),**meta))
        for tag in tuple(maps)+(FIXED if mode=="uniform" else ()):
            out[col("partial",tag)] = mix({m:out[col(m,tag)] for m in ex.MODELS})
        if mode=="uniform":
            for r in maps:
                validation[col("partial",r)] = mix({m:validation[col(m,r)] for m in ex.MODELS})
            for m in MODELS:
                best,loss = select({r:validation[col(m,r)].to_numpy() for r in maps},
                                   matrix.loc[vals,y].to_numpy())
                out[col(m,"chosen")] = out[col(m,best)]
                choices.append(dict(target=t,fold=name,model=m,rule=best,n=len(vals),
                                last_label=p.loc[vals,end].max(),first_test=p.forecast_date[te].min(),**loss))
        parts.append(out)
        print(mode,t,name,len(out),flush=True)
    d = pd.concat(parts,ignore_index=True)
    pd.testing.assert_frame_equal(d[INDEX+LABELS],ref[INDEX+LABELS])
    keys = CASES if mode=="uniform" else SIM
    if not np.isfinite(d[[col(m,k) for m in MODELS for k in keys]]).all().all():
        raise ValueError("Incomplete forecasts")
    if mode=="uniform":
        for m in ex.MODELS:
            for k,key in [("w0","6"),("w100","10"),("fix100","10fixed")]:
                np.testing.assert_allclose(d[col(m,k)],ref[col(m,key)],rtol=0,atol=1e-10)
    path = DATA/mode/f"base/{t}.parquet"
    common.atomic_parquet(path,d)
    logpath = outdir/f"fits/{t}.csv"
    detail = outdir/f"choices/{t}.csv"
    csv(logpath,log)
    csv(detail,choices if mode=="uniform" else similarity)
    return [stored,base_ref,path,logpath,detail]


def run(mode,workers):
    p = ex.panel()
    files = [ex.CONFIG,ex.ft.PROTOCOL,ex.ft.PATHS.panel,ex.ft.hist.OUTPUT,ex.CORE,ex.CONTEXT]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for spec in sorted(ex.ft.core.target_specs(),key=lambda s:s.name.startswith("t1")):
            files.extend(run_target(p,spec,pool,mode))
    common.atomic_json(DEST/mode/"fits/audit.json",dict(
        grid=GRID,files={str(f.as_posix()):common.sha256_file(f) for f in files}))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["uniform","similarity"])
    parser.add_argument("--workers",type=int,default=8)
    opts = parser.parse_args()
    with threadpool_limits(limits=1):
        run(opts.mode,opts.workers)
