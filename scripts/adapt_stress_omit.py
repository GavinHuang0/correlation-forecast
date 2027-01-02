"""Drop old first-half labels and independently retune the original four model families."""
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import pandas as pd
import numpy as np
from scripts import forecast_transfer as ft, learning_native as native
from scripts.adapt_stress_ridge import DEST, DATA, OMIT


def retained(start,end,year):
    return (end<pd.Timestamp(year,1,1)) | (start>pd.Timestamp(year,6,30))


def fit_target(p,spec,pool):
    t,y,end=spec.name,spec.response_column,spec.target_end_column or "forecast_date"
    short=t.startswith("t1")
    data,extra,brief=ft.matrices(p,spec)["brief"]
    cols=extra if short else brief
    if t=="t2_loo":
        cols=list(spec.core_features)+["loo_rth_rc_d","loo_rth_rc_w","loo_rth_rc_m"]
        data[cols[-3:]]=ft.core.correlation_to_fisher(p[cols[-3:]])
        np.testing.assert_allclose(data[cols],data[brief],atol=1e-10,rtol=0)
    ft.core.validate_feature_columns(cols)
    data=data[cols+[y]]
    dates,ends=p.forecast_date,p[end]
    eligible=[retained(dates,ends,year) for year in (2019,2020)]
    parts,logs=[],[]
    for f in ft.CONF["folds"]:
        name=f["name"]
        if name<"fold_03":
            continue
        tr,va,te=ft.partitions(p,spec,f)
        out=ft.frame(p,spec,te,name)
        jobs=[]
        for sector,a,b,k in [("pooled",tr,va,te),*native.base.local_blocks(p,tr,va,te,end)]:
            for tag,keep in zip(OMIT,eligible):
                idx=a[keep.loc[a].to_numpy()]
                if len(idx)>=len(a) or not keep.loc[b].all() or dates[b].min()<=pd.Timestamp("2020-06-30"):
                    raise ValueError("Invalid omitted period")
                job=pool.submit(native.estimate,data.loc[idx],data.loc[b],data.loc[k,cols],cols,y,short)
                jobs.append((sector,a,idx,b,k,tag,job))
        for sector,a,idx,b,k,tag,job in jobs:
            point,params=job.result()
            if sector=="pooled":
                out.loc[k,tag]=.75*point
            else:
                out.loc[k,tag]+=.25*point
            logs.append(dict(target=t,rule=tag,fold=name,sector=sector,train=len(idx),removed=len(a)-len(idx),
                last_label=ends[idx].max(),first_validation=dates[b].min(),last_valid_label=ends[b].max(),
                first_test=dates[k].min(),test=len(k),last_end=ends[k].max(),**params))
        parts.append(out)
        print(t,name,flush=True)
    result=pd.concat(parts,ignore_index=True)
    if not np.isfinite(result[OMIT]).all().all() or result.duplicated(ft.INDEX).any():
        raise ValueError("Invalid refits")
    path=DATA/f"omit/{t}.parquet"
    log=DEST/f"omit/{t}.csv"
    ft.common.atomic_parquet(path,result)
    ft.csv(log,logs)
    return [path,log]


if __name__=="__main__":
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=4) as workers:
        panel=ft.load()
        files=[ft.PATHS.panel,ft.hist.OUTPUT,ft.PROTOCOL]
        for spec in sorted(ft.core.target_specs(),key=lambda s:s.name.startswith("t1")):
            files.extend(fit_target(panel,spec,workers))
        ft.common.atomic_json(DEST/"omit/audit.json",dict(files={x.as_posix():ft.common.sha256_file(x) for x in files}))
