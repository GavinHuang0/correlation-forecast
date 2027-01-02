"""Exploratory 1F.2 checks for older examples with missing lags and the five-session regime model."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts.extend_fit import (ROOT,OUT,DATE,START,SEMI,PANEL,INDEX,LABELS,ft,ex,adapt,ind,
                               native,tuned_params,estimate,common,csv,training_mask,FOLDS)
from scripts.extend_evidence import score_table,subgroups


def refits(p,spec,state,pool):
    t,y,end=spec.name,spec.response_column,spec.target_end_column or DATE
    short=t.startswith("t1")
    data,cols=ex.matrix(p,spec)
    _,_,reg=ft.matrices(p,spec)["brief"]
    if not short:
        reg=cols
    ready=data[reg].notna().all(axis=1)
    early=p[DATE].lt(START)
    selectors={}
    if t.endswith("loo"):
        for tag,history in [("complete_four","four"),("complete_plus","plus")]:
            selectors[tag]=(training_mask(p,history)&(~early|ready)).to_numpy()
    if not short:
        for model in ("calm","risk"):
            selectors[model]=training_mask(p,"four").to_numpy()
    sets=tuned_params(t)
    logs,frames=[],[]
    for f in (native.base.FOLDS if short else FOLDS):
        fold=f["name"]
        i,j,k=ft.partitions(p,spec,dict(f,train_start="2013-01-01"))
        out=ft.frame(p,spec,k,fold)
        jobs=[]
        for sec,a,b,c in [("pooled",i,j,k),*native.base.local_blocks(p,i,j,k,end)]:
            cache={}
            for rule,mask in selectors.items():
                sel=a[mask[a]]
                key=("plain" if rule.startswith("complete") else rule,len(sel))
                if key not in cache:
                    if rule in ("calm","risk"):
                        job=pool.submit(adapt.estimate,data,cols,y,False,sel,b,c,state,rule)
                    else:
                        job=pool.submit(estimate,data,cols,y,short,sel,b,c,
                                        "fixed" if short else "native",sets[fold][sec] if short else None)
                    cache[key]=sel,job
                base,job=cache[key]
                if not sel.equals(base):
                    raise ValueError("Different eligibility")
                jobs.append((rule,sec,sel,b,c,job))
        for rule,sec,a,b,c,job in jobs:
            pred,meta=job.result()
            if sec=="pooled":
                out.loc[c,rule]=.75*pred
            else:
                out.loc[c,rule]+=.25*pred
            logs.append(dict(target=t,fold=fold,model=rule,sector=sec,old=len(a)-early[a].sum(),added=early[a].sum(),
                             last_label=p.loc[a,end].max(),first_valid=p.loc[b,DATE].min(),
                             last_valid_label=p.loc[b,end].max(),first_test=p.loc[c,DATE].min()))
        if not short:
            out["regime"]=(1-state[1][k])*out.calm+state[1][k]*out.risk
            out=out.drop(columns=["calm","risk"])
        frames.append(out)
    log=pd.DataFrame(logs)
    if not ((log.last_label<log.first_valid)&(log.last_valid_label<log.first_test)).all():
        raise ValueError("Timing")
    csv(ROOT/f"checks/{t}.csv",log)
    return pd.concat(frames,ignore_index=True)


def replay(t,d,states,flags):
    names=[k for k in d.columns if k in ("complete_four","complete_plus","regime")]
    df,x=ind.cal.features(t)
    z=ind.cal._align(df,d,names)
    level,_=ind.calibrate(t,df,x,z,states)
    p=ind.profile.baseline(t)
    days=ind.market_days(ind.cal.HORIZONS[t])
    work=p.join(days.set_index(DATE)[["vix","vix_change","market_move","market_abs"]]
             .rename(columns={"vix_change":"vix_jump"}),on=DATE,validate="m:1")
    results=p[ind.META].copy()
    for n in names:
        bias=level[n].where(~p.extended,p.baseline)
        results[n]=ind.downstream(t,work.assign(baseline=bias),ind.cal.cal.sessions(),flags,days)
    return results[results.fold.isin(ind.WINDOWS)].reset_index(drop=True)


def run():
    p=pd.read_parquet(PANEL)
    sessions=pd.DatetimeIndex([d["date"] for d in json.loads((OUT/"core/calendar.json").read_bytes())["sessions"]])
    risk=adapt.risk_level(*[p[c].to_numpy() for c in ("vix_lag1","lagged_realized_volatility","loo_r5")])
    state=sessions.get_indexer(p[DATE]),risk,p.vix_lag1.to_numpy()
    states,flags=ind.adaptive.market(),ind.gap_flags()
    paths=[PANEL]
    tables,details=[],[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for spec in sorted(ft.core.target_specs(),key=lambda s:s.name.startswith("t1")):
            t=spec.name
            if t=="t1_etf":
                continue
            d=refits(p,spec,state,pool)
            base=OUT/f"checks/base/{t}.parquet"
            common.atomic_parquet(base,d)
            q=replay(t,d,states,flags)
            refpath=adapt.OUT/f"final/{t}.parquet"
            ref=pd.read_parquet(refpath)
            pd.testing.assert_frame_equal(q[ind.META],ref[ind.META])
            q[["jump","session","smooth","tuned"]]=ref[["jump","session","smooth","tuned"]]
            comparisons={}
            if t.endswith("loo"):
                comparisons["complete"]=[("complete_four","tuned"),("complete_plus","tuned"),
                                           ("complete_plus","complete_four")]
            if t.startswith("t2"):
                comparisons["regime"]=[("regime","smooth"),("regime","tuned")]
            for n,_ in sum(comparisons.values(),[]):
                if not q.loc[q.extended,n].equals(q.loc[q.extended,"tuned"]):
                    raise ValueError("Changed event")
            dst=OUT/f"checks/final/{t}.parquet"
            common.atomic_parquet(dst,q)
            paths.extend([base,dst,refpath,ROOT/f"checks/{t}.csv"])
            for label,mask in [("other4",q.sector!=SEMI),("semi",q.sector==SEMI)]:
                sample=q.loc[mask].copy()
                s=score_table(sample,comparisons,"final")[0]
                tables.append(s.assign(scope=label))
                details.append(subgroups(sample,sum(comparisons.values(),[]),dict(target=t,scope=label,sample="final")))
            print(t,len(d),len(q),flush=True)
    table=pd.concat(tables,ignore_index=True)
    csv(ROOT/"checks/scores.csv",table)
    csv(ROOT/"checks/segments.csv",pd.concat(details,ignore_index=True))
    common.atomic_json(ROOT/"checks/audit.json",dict(files={k.as_posix():common.sha256_file(k) for k in paths}))
    print(table.query("scale=='z'")[["target","model","reference","scope","gain","lo","hi"]].round(3).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        run()
