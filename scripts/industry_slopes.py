"""Incremental pooled and industry-specific slopes on the current research forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import block_diag
from threadpoolctl import threadpool_limits

from scripts import forecast_evidence as ev
from scripts.forecast_transfer import ROOT, OUT, INDEX, KEYS, LABELS, common, csv, hist

RESULTS = ROOT/"industry/slopes"
OUTPUT = OUT/"industry/slopes"
TARGETS = ("t1_etf","t1_loo","t2_etf","t2_loo")
FOLDS = ("fold_10","fold_11","fold_12","fold_13")
META = [*INDEX, *LABELS, "target", "end_date", "extended", "session", "jump_event"]
MARKET = ["vix","vix_change","market_move","market_abs"]
FEATURES = ["relative_level","z5","z21",*MARKET,"spy_overnight","abs_overnight"]
ARMS = ("pooled","partial","separate")
PAIRS = [(m,"current") for m in ARMS] + [("partial","pooled"),("separate","pooled"),("partial","separate")]


def panel(target):
    paths = [OUT/f"jumps/stocks/{target}.parquet", OUT/"jumps/market1.parquet",hist.OUTPUT]
    digests = {}
    for p, filename in zip(paths,["jumps/stock_inputs","jumps/models","transfer/inputs"],strict=True):
        digest = common.sha256_file(p)
        if common.load_json(ROOT/f"{filename}.json")[p.as_posix()] != digest:
            raise ValueError(f"Input changed {p}")
        digests[p.as_posix()] = digest
    base = "reference" if target.startswith("t1") else "add_pre"
    d = pd.read_parquet(paths[0],columns=[*META,base,"spy_overnight"]).rename(columns={base:"current"})
    market = pd.read_parquet(paths[1],columns=["forecast_date",*MARKET])
    pair = target.split("_")[1]
    lags = [f"{pair}_r{n}" for n in (5,21)]
    prior = pd.read_parquet(paths[2],columns=[*KEYS,*lags])
    d = d.merge(market,on="forecast_date",how="left",validate="m:1").merge(
        prior,on=KEYS,how="left",validate="1:1")
    d[["z5","z21"]] = np.arctanh(d[lags].to_numpy().clip(-.995,.995))
    d["abs_overnight"] = d.spy_overnight.abs()
    d = d.sort_values(INDEX).reset_index(drop=True)
    if (tuple(d.fold.unique())!=FOLDS or not d.target.eq(target).all() or d.duplicated(INDEX).any()
            or not d.groupby("forecast_date").stock.nunique().eq(30).all()
            or not d.groupby(["forecast_date","sector"]).stock.nunique().eq(6).all()
            or d.end_date.max()>pd.Timestamp("2026-06-30") or d.end_date.lt(d.forecast_date).any()
            or not np.isfinite(d[["current",*FEATURES[1:],*LABELS]]).all().all()):
        raise ValueError("Unbalanced or invalid forecast history")
    return d,digests


def design(tr,te):
    """Compute common transformations, separately within each sector, on training rows only."""
    centers = tr.groupby("stock").current.mean()
    def raw(d):
        x = d.assign(relative_level=d.current-d.stock.map(centers))[FEATURES].to_numpy(float)
        if not np.isfinite(x).all():
            raise ValueError("Missing stock center or features")
        return x
    x,v = raw(tr),raw(te)
    mu,sd = x.mean(0),x.std(0)
    def scaled(a):
        z = np.divide(a-mu,sd,out=np.zeros_like(a),where=sd>1e-9).clip(-4,4)
        return np.column_stack([np.ones(len(a)),z])
    return scaled(x),scaled(v)


def coefficients(xy,penalty=2.):
    """Minimize total SSE + sum n_g (||b_g||² + penalty ||b_g - b_bar||²)."""
    if not xy or not np.isfinite(penalty) or penalty<0:
        raise ValueError("Invalid shrinkage")
    n = np.asarray([len(x) for x,y in xy],float)
    if np.min(n)<=0:
        raise ValueError("Missing industry")
    k = xy[0][0].shape[1]
    gram = [x.T@x+np.eye(k)*len(x) for x,y in xy]
    rhs = [x.T@y for x,y in xy]
    pooled = np.linalg.solve(sum(gram),sum(rhs))
    separate = np.stack([np.linalg.solve(a,b) for a,b in zip(gram,rhs,strict=True)])
    # Eliminate the row-weighted common coefficient analytically.
    contrast = np.diag(n) - np.outer(n,n)/n.sum()
    normal = block_diag(*gram) + penalty*np.kron(contrast,np.eye(k))
    partial = np.linalg.solve(normal,np.concatenate(rhs)).reshape(len(xy),k)
    return dict(pooled=np.tile(pooled,(len(xy),1)),partial=partial,separate=separate)


def fit_fold(d,fold):
    train = d.loc[d.fold.lt(fold)&~d.extended]
    test = d.loc[d.fold.eq(fold)]
    if train.empty or test.empty or train.end_date.max()>=test.forecast_date.min():
        raise ValueError("Empty split or incomplete outcomes")
    groups,inputs,rows = [],[],[]
    for sector, now in test.groupby("sector"):
        tr = train.loc[train.sector.eq(sector)]
        if tr.empty:
            raise ValueError(f"Missing industry {sector}")
        x,v = design(tr,now)
        inputs.append((x,(tr.actual_fisher_z-tr.current).to_numpy()))
        groups.append((sector,now.index,v))
        rows.append(dict(target=d.target.iloc[0],fold=fold,sector=sector,train=len(tr),
                         train_dates=tr.forecast_date.nunique(),last_end=tr.end_date.max(),
                         first_forecast=now.forecast_date.min(),test=len(now),protected=now.extended.sum()))
    bets = coefficients(inputs)
    out = test[[*META,"current"]].copy()
    betas = []
    for i,(sector,ix,v) in enumerate(groups):
        for arm,coef in bets.items():
            delta = v@coef[i]
            out.loc[ix,arm] = out.current.loc[ix]+np.where(out.extended.loc[ix],0.,delta)
            betas.append(dict(target=d.target.iloc[0],fold=fold,sector=sector,model=arm,
                              **dict(zip(["intercept",*FEATURES],coef[i],strict=True))))
    if (not np.isfinite(out[list(ARMS)]).all().all() or
            not out.loc[out.extended,list(ARMS)].eq(out.current[out.extended],axis=0).all().all()):
        raise ValueError("Invalid or unprotected predictions")
    return out,rows,betas


def subsets(d):
    masks = dict(jumps=d.jump_event.eq(1),quiet=d.jump_event.eq(0),
                 ordinary=~d.extended,protected=d.extended,omit_2025H1=d.fold.ne("fold_11"))
    if d.target.iat[0].startswith("t2"):
        masks.update({f"phase_{i}":d.session.mod(5).eq(i) for i in range(5)})
    for sec in d.sector.unique():
        masks["omit_"+sec] = d.sector.ne(sec)
    loss = d[["current",*ARMS]].sub(d.actual_fisher_z,axis=0).pow(2)
    for name,mask in masks.items():
        if not mask.any():
            continue
        sums = loss[mask].sum()
        for model,ref in PAIRS:
            yield dict(target=d.target.iat[0],sample=name,model=model,reference=ref,
                       rows=mask.sum(),dates=d.loc[mask,"forecast_date"].nunique(),
                       gain=100*(1-sums[model]/sums[ref]))


def run():
    scores,metrics,coeff,dates,subs,hashes = [],[],[],[],[],{}
    for t in TARGETS:
        p,digests = panel(t)
        hashes.update(digests)
        blocks=[]
        for fold in FOLDS[1:]:
            out,rows,betas = fit_fold(p,fold)
            blocks.append(out)
            dates.extend(rows)
            coeff.extend(betas)
        d = pd.concat(blocks,ignore_index=True)
        for sample,block in [("all",d),*d.groupby("sector")]:
            sc,me = ev.evaluate(block,{"slopes":PAIRS},sample=sample)
            scores.append(sc)
            metrics.append(me)
        subs.extend(subsets(d))
        path = OUTPUT/f"{t}.parquet"
        common.atomic_parquet(path,d)
        hashes[path.as_posix()]=common.sha256_file(path)
    sc = pd.concat(scores,ignore_index=True)
    for name,data in dict(scores=sc,metrics=pd.concat(metrics,ignore_index=True),coefficients=coeff,
                          training=dates,subsets=subs).items():
        csv(RESULTS/f"{name}.csv",data)
    common.atomic_json(RESULTS/"audit.json",hashes)
    print(sc.query('sample=="all" and scale=="z"')[["target","model","reference","gain","lo","hi","wins"]]
          .round(3).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
