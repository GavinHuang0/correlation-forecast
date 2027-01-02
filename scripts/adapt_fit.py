"""1D.1 and 1D.3. Historical row weights with uniformly scored validation."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import forecast_transfer as ft, industry_forecasts as ind
from scripts import weight_estimator as est, learning_native as native
from scripts.forecast_transfer import common, csv, INDEX, LABELS

ROOT, OUT = ft.ROOT/"adaptation", ft.OUT/"adaptation"
DATE = "forecast_date"
DECAY = ("h126","h252","h504","h1008")
HISTORY = ("full","roll3","roll5",*DECAY,"floor","mix")
STATE = ("stress","match","smooth","joint")
EXPERTS = ("calm","risk","calmtime","risktime")
FITS = (*DECAY,"floor","stress",*EXPERTS)
MODELS = HISTORY + STATE


def risk_level(vix,vol,corr):
    """Ex-ante score, on each stock using available prior-session features only."""
    u = np.clip((vix-15.)/12.,0,1)
    v = np.clip((vol-.009)/.016,0,1)
    c = np.clip((corr-.50)/.30,0,1)
    # Fall back to the lagged VIX component when a local lag is missing.
    z = .5*u + .25*np.where(np.isfinite(v),v,u) + .25*np.where(np.isfinite(c),c,u)
    if not np.isfinite(z).all():
        raise ValueError("Invalid risk level")
    return z


def weights(rule,age,risk,vix):
    if len(age)==0 or np.any(age<=0):
        raise ValueError("Need strictly earlier sessions")
    if rule in DECAY:
        a = np.exp2(-age/float(rule[1:]))
    else:
        floor = .25+.75*np.exp2(-age/252.)
        if rule=="floor":
            a = floor
        elif rule=="stress":
            a = np.where(vix>=25.,1.,floor)
        elif rule in EXPERTS:
            a = .20+.80*(risk if rule.startswith("risk") else 1.-risk)
            if rule.endswith("time"):
                a *= floor
        else:
            raise KeyError(rule)
    if not np.isfinite(a).all() or a.min()<=0:
        raise ValueError("Invalid weights")
    return a/a.mean()


def fit(data,cols,y,short,a,b,k,w,r):
    """Fit on a, tune on unweighted b, then refit using new weights r on a+b."""
    train,val,test=data.loc[a],data.loc[b],data.loc[k,cols]
    x,z = train[cols].to_numpy(float),val[cols].to_numpy(float)
    u,v=train[y].to_numpy(float),val[y].to_numpy(float)
    xt,xv=est.preprocess(x,z,w)
    params=est.choose_linear(xt,u,xv,v,w,np.ones(len(v)),short)
    h,n=0.,0
    if short:
        model=est.tree(train[cols],u,w,est.TREE["n_estimators"],(val[cols],v,np.ones(len(v))))
        n=int(model.best_iteration)+1
        lin=est.linear(xt,u,xv,w,short,params)
        tree=model.predict(val[cols])
        h=native.base.select_blend(v,tree,lin)
    full=data.loc[a.append(b)]
    response=full[y].to_numpy(float)
    point=np.zeros(len(k))
    if h<1:
        x,z=est.preprocess(full[cols].to_numpy(float),test.to_numpy(float),r)
        point += (1-h)*est.linear(x,response,z,r,short,params)
    if h>0:
        point += h*est.tree(full[cols],response,r,n).predict(test)
    return point,dict(alpha=params["alpha"],ratio=params.get("l1_ratio",1.),trees=n,tree_weight=h)


def estimate(data,cols,y,short,i,j,k,state,rule):
    if rule in ("full","roll3","roll5"):
        pred,meta=native.estimate(data.loc[i],data.loc[j],data.loc[k,cols],cols,y,short)
        return pred,dict(meta,effective=len(i)+len(j))
    def make(idx,cut):
        age=state[0][cut].min()-state[0][idx]
        return weights(rule,age,state[1][idx],state[2][idx])
    w,r=make(i,j),make(i.append(j),k)
    pred,meta=fit(data,cols,y,short,i,j,k,w,r)
    return pred,dict(meta,effective=r.sum()**2/(r@r))


def compose(d,risk):
    d["mix"]=(d.full+d.roll3)/2
    d["match"]=np.where(risk>=.5,d.risk,d.calm)
    d["smooth"]=(1-risk)*d.calm+risk*d.risk
    d["joint"]=(1-risk)*d.calmtime+risk*d.risktime
    d["risk_score"]=risk
    return d.drop(columns=list(EXPERTS))


def run_target(p,spec,pool,state):
    t,y,end=spec.name,spec.response_column,spec.target_end_column or DATE
    short=t.startswith("t1")
    z,r,s=ft.matrices(p,spec)["brief"]
    cols=r if short else s
    if t=="t2_loo":
        cols=list(spec.core_features)+["loo_rth_rc_d","loo_rth_rc_w","loo_rth_rc_m"]
        z[cols[-3:]]=ft.core.correlation_to_fisher(p[cols[-3:]])
        np.testing.assert_allclose(z[cols],z[s],atol=1e-10,rtol=0)
    ft.core.validate_feature_columns(cols)
    z=z[cols+[y]]
    existing=native.OUTPUT/f"{t}.parquet"
    prior=pd.read_parquet(existing)
    parts,logs=[],[]
    for f in ft.CONF["folds"]:
        name=f["name"]
        if name>"fold_13":
            continue
        i,j,k=ft.partitions(p,spec,f)
        d=ft.frame(p,spec,k,name)
        tasks=[]
        reuse=name>="fold_06"
        if reuse:
            saved=prior.loc[prior.fold==name].reset_index(drop=True)
            pd.testing.assert_frame_equal(saved[INDEX+LABELS],d[INDEX+LABELS].reset_index(drop=True))
            for rule,tag in [("full","all"),("roll3","3"),("roll5","5")]:
                d[rule]=(.75*saved["pooled_"+tag]+.25*saved["separate_"+tag]).to_numpy()
        for sector,a,b,c in [("pooled",i,j,k),*native.base.local_blocks(p,i,j,k,end)]:
            jobs={}
            for rule in (FITS if reuse else ("full","roll3","roll5",*FITS)):
                ix=native.clip(p[DATE],a,b,f,int(rule[-1]))[0] if rule.startswith("roll") else a
                key=(rule if rule in FITS else "full",len(ix))
                if key not in jobs:
                    jobs[key]=pool.submit(estimate,z,cols,y,short,ix,b,c,state,rule)
                tasks.append((sector,ix,b,c,rule,jobs[key]))
        for sector,a,b,c,rule,task in tasks:
            pred,record=task.result()
            if sector=="pooled":
                d.loc[c,rule]=.75*pred
            else:
                d.loc[c,rule]+=.25*pred
            logs.append(dict(target=t,fold=name,rule=rule,sector=sector,train=len(a),validation=len(b),
                last_train=p[end][a].max(),first_validation=p[DATE][b].min(),last_validation=p[end][b].max(),
                first_test=p[DATE][c].min(),last_test=p[end][c].max(),**record))
        parts.append(compose(d,state[1][k]))
        print(t,name,len(d),flush=True)
    panel=pd.concat(parts,ignore_index=True)
    log=pd.DataFrame(logs)
    if (not np.isfinite(panel[list(MODELS)]).all().all() or panel.duplicated(INDEX).any()
        or not (log.last_train<log.first_validation).all() or not (log.last_validation<log.first_test).all()
        or log.last_test.max()>pd.Timestamp("2026-06-30")):
        raise ValueError("Timing or alignment violation")
    path=OUT/f"base/{t}.parquet"
    meta=ROOT/f"fits/{t}.csv"
    common.atomic_parquet(path,panel)
    csv(meta,log)
    return [existing,path,meta]


def run(workers):
    panel=ft.load()
    sessions=ind.cal.cal.sessions()
    pos=sessions.get_indexer(panel[DATE])
    if (pos<0).any() or not panel.asof_session.lt(panel[DATE]).all() or not panel.index.equals(pd.RangeIndex(len(panel))):
        raise ValueError("Bad session alignment")
    risk=risk_level(*[panel[c].to_numpy(float) for c in ("vix_lag1","lagged_realized_volatility","loo_r5")])
    state=(pos,risk,panel.vix_lag1.to_numpy(float))
    files=[ft.PATHS.panel,ft.PROTOCOL,ft.hist.OUTPUT]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for spec in sorted(ft.core.target_specs(),key=lambda s:s.name.startswith("t1")):
            files.extend(run_target(panel,spec,pool,state))
    common.atomic_json(ROOT/"fits/audit.json",dict(models=MODELS,
                       files={p.as_posix():common.sha256_file(p) for p in files}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=9)
    with threadpool_limits(limits=1):
        run(parser.parse_args().workers)
