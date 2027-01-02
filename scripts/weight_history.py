"""1C. Refit native model families over two and five years at eight and ten training stocks."""
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.weight_fit import DEST, DATA, ex, MODELS, mix, common, csv
from scripts.forecast_transfer import INDEX, LABELS
from scripts import learning_native as native

AGES = (2,5)
WIDTHS = ("8a","8b","10")


def fit_one(p,spec,pool):
    t,label,end = spec.name,spec.response_column,spec.target_end_column or "forecast_date"
    sets = ex.designs()
    keep = {w:p.stock.isin(s).to_numpy() for w,s in sets.items()}
    matrix,cols = ex.matrix(p,spec)
    ref = ex.DATA/f"base/{t}.parquet"
    earlier = pd.read_parquet(ref)
    parts,logs = [],[]
    for fold in ex.base.FOLDS:
        name = fold["name"]
        tr,va,te = ex.blocks(p,spec,fold,p.stock.isin(sets["6"]))
        test = ex.ft.frame(p,spec,te,name)
        jobs = []
        for s,i,j,k in [("pooled",tr,va,te),*ex.base.local_blocks(p,tr,va,te,end)]:
            xt = matrix.loc[k,cols]
            for year in AGES:
                idx,start,clipped = native.clip(p.forecast_date,i,j,fold,year)
                for w in WIDTHS:
                    key = w+"y"+str(year)
                    a,b = idx[keep[w][idx]],j[keep[w][j]]
                    if clipped:
                        # Fold 06's requested five-year interval begins before the first eligible row.
                        if not idx.equals(i):
                            raise ValueError("Unexpected clipped interval")
                        job = None
                    else:
                        job = pool.submit(native.estimate,matrix.loc[a],matrix.loc[b],xt,cols,label,t.startswith("t1"))
                    jobs.append((s,w,key,a,b,k,job))
        for s,w,key,a,b,k,job in jobs:
            m = "pooled" if s=="pooled" else "separate"
            if job is None:
                archive = earlier.loc[earlier.fold.eq(name)].set_index(INDEX)
                y = archive.loc[pd.MultiIndex.from_frame(test.loc[k,INDEX]),m+"_"+w].to_numpy()
                meta = {}
            else:
                y,meta = job.result()
            test.loc[k,m+"_"+key] = y
            logs.append(dict(target=t,fold=name,sector=s,rule=key,reused=job is None,
                        train=len(a),valid=len(b),train_names=p.stock[a].nunique(),validation_names=p.stock[b].nunique(),
                        first=p.forecast_date[a].min(),last_train=p[end][a].max(),
                        first_valid=p.forecast_date[b].min(),last_validation=p[end][b].max(),
                        first_test=p.forecast_date[k].min(),**meta))
        for w in WIDTHS:
            for age in AGES:
                key = w+"y"+str(age)
                test["partial_"+key] = mix({m:test[m+"_"+key] for m in ex.MODELS})
        parts.append(test)
        print("history",t,name,len(test),flush=True)
    d = pd.concat(parts,ignore_index=True)
    pd.testing.assert_frame_equal(d[INDEX+LABELS],earlier[INDEX+LABELS])
    pred = [f"{m}_{w}y{a}" for w in WIDTHS for a in AGES for m in MODELS]
    log = pd.DataFrame(logs)
    if (not np.isfinite(d[pred]).all().all() or not (log.last_train<log.first_valid).all()
            or not (log.last_validation<log.first_test).all()):
        raise ValueError("Invalid fit or timing")
    path = DATA/f"history/base/{t}.parquet"
    logpath = DEST/f"history/fits/{t}.csv"
    common.atomic_parquet(path,d)
    csv(logpath,log)
    return [ref,path,logpath]


def run(workers):
    p = ex.panel()
    files = [ex.CONFIG,ex.ft.PROTOCOL,ex.ft.PATHS.panel,ex.ft.hist.OUTPUT,ex.CORE,ex.CONTEXT]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for spec in sorted(ex.ft.core.target_specs(),key=lambda s:s.name.startswith("t1")):
            files.extend(fit_one(p,spec,pool))
    common.atomic_json(DEST/"history/fits/audit.json",
        dict(ages=AGES,widths=WIDTHS,files={f.as_posix():common.sha256_file(f) for f in files}))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=8)
    with threadpool_limits(limits=1):
        run(parser.parse_args().workers)
