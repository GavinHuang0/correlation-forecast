"""1D.2. Change memory independently of the underlying forecast and replay later steps."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts.adapt_fit import ft,ind,OUT,ROOT,common,csv,INDEX,MODELS,DATE

CAL=ind.cal
HALVES=(21,63,126,252,504)
STATIC=("equal",)+tuple(f"m{k}" for k in HALVES)+("shrink",)
ONLINE=("online252","online63","split","reverse_split","accelerate","half_split")
CROSS=("h252","floor","mix","joint","stress")
MORE=("online21","online126","online504","online_equal","frozen63","frozen252")
COMBINE=("smooth","match")
BASE=(*MODELS,"tuned")


def memory(t,d,x,forecasts):
    """Prior-half joint regressions and daily updating of calendar-neutral levels."""
    cols=CAL._design(CAL.HORIZONS[t])[1]["joint"]
    design=x[cols].to_numpy(float)
    sessions=CAL.cal.sessions()
    starts=sessions.get_indexer(d[DATE].iloc[::30])
    ends=sessions.get_indexer(d.end_date.iloc[::30])
    if ((starts<0).any() or not np.all(ends-starts==CAL.HORIZONS[t]-1)
        or not np.all(np.diff(starts)>0) or not d.groupby(DATE).size().eq(30).all()):
        raise ValueError("Unaligned labels")
    stocks=d.stock.to_numpy().reshape(-1,30)
    if not (stocks==stocks[:1]).all():
        raise ValueError("Stock ordering")
    sector=d.sector.iloc[:30].to_numpy()
    by_sector=(sector[:,None]==sector[None,:]).astype(float)/6
    if not np.allclose(by_sector.sum(1),1):
        raise ValueError("Expected five groups of six")
    # Remove only the event effects for the stock, sector and market level updates.
    evt=np.array([not c.startswith(("stock_","sector_")) and c!="constant" for c in cols])
    models=["tuned",*CROSS,*COMBINE]
    raw=forecasts[models].to_numpy()
    resid=(d.actual_fisher_z.to_numpy()[:,None]-raw).reshape(-1,30,len(models))
    day=d.fold.iloc[::30].to_numpy()
    pieces,logs=[],[]
    for fold in CAL.TEST:
        a,b=day<fold,day==fold
        n=int(a.sum())
        if ends[a].max()>=starts[b].min() or n<126:
            raise ValueError("Insufficient earlier labels")
        train,test=design[np.repeat(a,30)],design[np.repeat(b,30)]
        y=resid[a].reshape(-1,len(models))
        baseline=raw[np.repeat(b,30)]
        out={}
        for k in (None,*HALVES):
            age=ends[a].max()-ends[a]
            w=np.ones(n) if k is None else np.exp2(-age/k)
            root=np.repeat(np.sqrt(w),30)[:,None]
            beta,_,rank,_=np.linalg.lstsq(train*root,y*root,rcond=None)
            if rank!=design.shape[1]:
                raise ValueError("Calendar rank failure")
            if k is None:
                uniform=beta
            value=baseline+test@beta
            out["equal" if k is None else f"m{k}"]=value[:,0]
            if k==126:
                for j,name in enumerate(CROSS,1):
                    out[name+"_m126"]=value[:,j]
        out["shrink"]=.5*(out["m63"]+out["equal"])
        # The calendar model is locked for the half. A prior date contributes only after its close.
        calendar=(design[:,evt]@uniform[evt]).reshape(resid.shape)
        y0=resid-calendar
        obs=np.flatnonzero(b)
        neutral=baseline+calendar[b].reshape(baseline.shape)
        delta,alert,latest=online_levels(starts,ends,y0,obs,by_sector)
        for name,v in delta.items():
            out[name]=neutral[:,0]+v[:,:,0].ravel()
        for j,name in enumerate(CROSS,1):
            out[name+"_split"]=neutral[:,j]+delta["split"][:,:,j].ravel()
        for name in COMBINE:
            j=models.index(name)
            for variant in ("online63","online252"):
                out[name+"_"+variant]=neutral[:,j]+delta[variant][:,:,j].ravel()
        pieces.append(pd.DataFrame(out))
        logs.append(dict(target=t,fold=fold,train_dates=n,test_dates=len(obs),
                         earlier_end=d.end_date.iloc[30*(n-1)],first_test=d[DATE].iloc[30*n],
                         alerts=alert.sum(),min_lag=(starts[b]-latest).min()))
    return pd.concat(pieces,ignore_index=True),logs


def online_levels(starts,ends,y,obs,sector):
    """Daily levels use strictly mature errors. Use the tuned model for the shock flag."""
    if (np.any(starts>ends) or not np.all(np.diff(ends)>0) or not np.all(np.diff(starts)>0)
        or y.shape[:2]!=(len(starts),len(sector))):
        raise ValueError("Invalid chronological panel")
    age=starts[obs,None]-ends[None,:]
    valid=age>0
    counts=valid.sum(1)
    if counts.min()<126:
        raise ValueError("Short history")
    latest=ends[counts-1]
    if (latest>=starts[obs]).any():
        raise ValueError("Premature feedback")
    averages={}
    for k in HALVES:
        w=np.where(valid,np.exp2(-np.maximum(age,0)/k),0.)
        w/=w.sum(1,keepdims=True)
        averages[k]=(w@y.reshape(len(y),-1)).reshape(len(obs),*y.shape[1:])
    def parts(z):
        common=z.mean(1,keepdims=True)
        group=sector@z
        return common,group-common,z-group
    fast=parts(averages[21])
    middle=parts(averages[63])
    slow=parts(averages[252])
    sep=fast[0]+middle[1]+slow[2]
    reverse=slow[0]+middle[1]+fast[2]
    errors=np.abs(y[:,:,0].mean(1))
    # A recently realized large common error triggers faster updating.
    alert=np.array([errors[m-1]>np.quantile(errors[m-126:m-1],.9) for m in counts])
    shift=np.where(alert[:,None,None],averages[21],averages[252])
    out={f"online{k}":averages[k] for k in HALVES}
    out.update(split=sep,reverse_split=reverse,accelerate=shift,half_split=(averages[252]+sep)/2)
    out["online_equal"]=(valid.astype(float)@y.reshape(len(y),-1)/counts[:,None]).reshape(sep.shape)
    for k in (63,252):
        out[f"frozen{k}"]=np.broadcast_to(averages[k][:1],sep.shape)
    return out,alert,latest


def run_one(t,states,flags):
    base=OUT/f"base/{t}.parquet"
    tuned=ind.DATA/f"{t}.parquet"
    reference=ft.OUT/f"learning/final/{t}.parquet"
    old=pd.read_parquet(reference)
    previous=pd.read_parquet(tuned)
    d,x=CAL.features(t)
    raw=CAL._align(d,pd.read_parquet(base),list(MODELS))
    key="partial_local" if t.startswith("t1") else "partial"
    raw["tuned"]=ind.raw_fits(t,d,False)[key]
    levels,log=ind.calibrate(t,d,x,raw,states)
    extra,checks=memory(t,d,x,raw)
    levels=levels.join(extra)
    p=ind.profile.baseline(t)
    mask=d.fold.isin(CAL.TEST)
    pd.testing.assert_frame_equal(p[INDEX],d.loc[mask,INDEX].reset_index(drop=True))
    days=ind.market_days(CAL.HORIZONS[t])
    sessions=CAL.cal.sessions()
    fields=days.set_index(DATE)[["vix","vix_change","market_move","market_abs"]]
    work=p.join(fields.rename(columns={"vix_change":"vix_jump"}),on=DATE,validate="m:1")
    out=p[ind.META].join(raw.loc[mask].reset_index(drop=True).add_prefix("base_"))
    for name in levels:
        candidate=levels[name].where(~p.extended,p.baseline)
        out[name]=ind.downstream(t,work.assign(baseline=candidate),sessions,flags,days)
    out=out.loc[out.fold.isin(ind.WINDOWS)].reset_index(drop=True)
    for q in (old,previous):
        pd.testing.assert_frame_equal(q[ind.META],out[ind.META])
    out[["jump","session"]]=previous[["jump","session"]]
    for name,s in [("full","all"),("roll3","3"),("roll5","5")]:
        for pre in ("base_",""):
            np.testing.assert_allclose(out[pre+name],old[pre+"partial_"+s],rtol=0,atol=1e-10)
    np.testing.assert_allclose(out.tuned,previous[key],rtol=0,atol=1e-10)
    if t.endswith("loo"):
        np.testing.assert_allclose(out.equal,out.tuned,rtol=0,atol=1e-10)
    if not out.loc[out.extended,levels.columns].eq(previous.loc[out.extended,key],axis=0).all().all():
        raise ValueError("Earnings protection changed")
    if not np.isfinite(out[levels.columns]).all().all():
        raise ValueError("Incomplete candidate")
    dest=OUT/f"final/{t}.parquet"
    common.atomic_parquet(dest,out)
    csv(ROOT/f"final/{t}.csv",checks)
    print(t,len(out),len(levels.columns),out.extended.sum(),flush=True)
    return [base,tuned,reference,dest,ind.DATA/f"base/{t}.parquet",ind.DATA/f"ridge/{t}.parquet",
            ft.OUT/f"jumps/market{CAL.HORIZONS[t]}.parquet",ft.OUT/f"protected/{t}.parquet"]


def main():
    states=ind.adaptive.market()
    flags=ind.gap_flags()
    files=[ind.DATA/"gap_flags.parquet",ft.OUT/"jumps/response.parquet",ft.PATHS.panel]
    for t in sorted(ind.TARGETS,key=lambda t:t.startswith("t1")):
        files.extend(run_one(t,states,flags))
    common.atomic_json(ROOT/"final/audit.json",dict(files={p.as_posix():common.sha256_file(p) for p in files}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
