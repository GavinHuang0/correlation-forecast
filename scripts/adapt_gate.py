"""Exploratory five-session check. Keep the two fitted experts and change only their gate."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import adapt_fit as a, forecast_evidence as ev, industry_evidence as ie
from scripts.adapt_fit import ft,ind,OUT,ROOT,INDEX,DATE,csv,common

NAMES=("flat","delayed","inverted","vix_only","smooth","match","full")


def experts(p,spec,state,pool):
    t,y,end=spec.name,spec.response_column,spec.target_end_column
    data,_,cols=ft.matrices(p,spec)["brief"]
    if t=="t2_loo":
        cols=list(spec.core_features)+["loo_rth_rc_d","loo_rth_rc_w","loo_rth_rc_m"]
        data[cols[-3:]]=ft.core.correlation_to_fisher(p[cols[-3:]])
    data=data[cols+[y]]
    result=[]
    for f in ft.CONF["folds"]:
        if f["name"]>"fold_13":
            continue
        i,j,k=ft.partitions(p,spec,f)
        d=ft.frame(p,spec,k,f["name"])
        jobs=[]
        for group,b,c,h in [("pooled",i,j,k),*a.native.base.local_blocks(p,i,j,k,end)]:
            for rule in ("calm","risk"):
                task=pool.submit(a.estimate,data,cols,y,False,b,c,h,state,rule)
                jobs.append((rule,group,h,task))
        for rule,group,h,task in jobs:
            if group=="pooled":
                d.loc[h,rule]=.75*task.result()[0]
            else:
                d.loc[h,rule]+=.25*task.result()[0]
        result.append(d)
    d=pd.concat(result)
    prior=pd.read_parquet(OUT/f"base/{t}.parquet")
    pd.testing.assert_frame_equal(d[INDEX].reset_index(drop=True),prior[INDEX])
    lagged=pd.Series(state[1],index=pd.MultiIndex.from_arrays([state[0],p.stock]))
    old=lagged.reindex(pd.MultiIndex.from_arrays([state[0][d.index]-20,d.stock])).fillna(.5)
    u=state[1][d.index]
    v=np.clip((state[2][d.index]-15.)/12.,0,1)
    for rule,w in dict(flat=.5,delayed=old.to_numpy(),inverted=1-u,vix_only=v,smooth=u,match=(u>=.5).astype(float)).items():
        d[rule]=d.calm*(1-w)+d.risk*w
    d=d.reset_index(drop=True)
    d["full"]=prior.full
    np.testing.assert_allclose(d[["smooth","match"]],prior[["smooth","match"]],atol=1e-10,rtol=0)
    return d


def run():
    p=ft.load()
    sessions=ind.cal.cal.sessions()
    pos=sessions.get_indexer(p[DATE])
    score=a.risk_level(*[p[c].to_numpy() for c in ("vix_lag1","lagged_realized_volatility","loo_r5")])
    states=ind.adaptive.market()
    flags=ind.gap_flags()
    tables,segments=[],[]
    groups={"same_fits":[("smooth",k) for k in ("flat","delayed","inverted","vix_only","match")],
            "full":[(k,"full") for k in NAMES[:-1]]}
    paths=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for spec in ft.core.target_specs():
            t=spec.name
            if not t.startswith("t2"):
                continue
            raw=experts(p,spec,(pos,score,p.vix_lag1.to_numpy()),pool)
            table=ev.evaluate(raw,groups,"2020_base")[0]
            tables.append(table)
            core,x=ind.cal.features(t)
            pp=ind.profile.baseline(t)
            days=ind.market_days(5)
            work=pp.join(days.set_index(DATE)[["vix","vix_change","market_move","market_abs"]]
                         .rename(columns={"vix_change":"vix_jump"}),on=DATE,validate="m:1")
            z=ind.cal._align(core,raw,list(NAMES))
            levels,_=ind.calibrate(t,core,x,z,states)
            out=pp[ind.META].copy()
            for k in NAMES:
                baseline=levels[k].where(~pp.extended,pp.baseline)
                out[k]=ind.downstream(t,work.assign(baseline=baseline),sessions,flags,days)
            out=out.loc[out.fold.isin(ind.WINDOWS)].reset_index(drop=True)
            prior=pd.read_parquet(OUT/f"final/{t}.parquet")
            pd.testing.assert_frame_equal(out[ind.META],prior[ind.META])
            np.testing.assert_allclose(out[["smooth","match","full"]],prior[["smooth","match","full"]],atol=1e-10,rtol=0)
            out[["jump","session"]]=prior[["jump","session"]]
            tables.append(ev.evaluate(out,groups,"final")[0])
            segments.append(ie.subgroup(out,sum(groups.values(),[])))
            for tag,d in [("base",raw),("final",out)]:
                path=OUT/f"gate/{tag}/{t}.parquet"
                common.atomic_parquet(path,d)
                paths.append(path)
    scores=pd.concat(tables,ignore_index=True)
    csv(ROOT/"gate/scores.csv",scores)
    csv(ROOT/"gate/segments.csv",pd.concat(segments,ignore_index=True))
    common.atomic_json(ROOT/"gate/audit.json",dict(files={x.as_posix():common.sha256_file(x) for x in paths}))
    print(scores.query("model=='smooth' and scale=='z'")[["target","sample","reference","gain","lo","hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
