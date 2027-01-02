"""4A–B. Align historical predictions and build fixed and earlier-only combinations."""
from itertools import combinations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.shock_reference import (DATE,H,HISTORY,KEYS,META,SEMI,STORE,TARGETS,common,csv)
from scripts.forecast_shortlist import OPTIONS

ROOT=HISTORY/"selection"
OUT=STORE/"selection"
ADAPT=OPTIONS["adaptation/final"][1:]+("match","smooth_online63","online252")
NIGHT=OPTIONS["shocks/adjust"]
HISTORY_RULES=OPTIONS["shocks/checks"]
ARCHIVE=("pooled",*ADAPT,*NIGHT,*HISTORY_RULES,"guarded_long")
HYBRID=tuple("hy_"+tag for tag in ("fixed63","fixed252","fixedsplit","fixedsmooth",
                                    "refit63","refit252","refitsplit","refitsmooth","path252"))
MENU=("current","path_quarter","hy_refit252","hy_refit63")
MIX={"mix_history":("prior_only","fixed25"),
     "mix_63":("current","hy_refit63"),
     "mix_252":("current","hy_refit252"),
     "mix_split":("current","hy_refitsplit"),
     "mix_three":MENU[:3],"mix_four":MENU}
FIXED=("path_lag","path_quarter",*MIX)
UPDATE=("past_best","past_weights")
MACRO=("ppi","report_prices","report_both","mix_ppi","mix_prices","mix_both")
FAMILIES={"4A":ARCHIVE,"4B_hybrid":HYBRID,"4B_fixed":FIXED,"4B_adaptive":UPDATE,"4B_macro":MACRO}
MODELS=sum(FAMILIES.values(),())
REFS=("registered","benchmark","current")
WINDOWS=("fold_10","fold_11","fold_12","fold_13")


def incumbent(t):
    return "combined" if H[t]==1 else "prior_only"


def choose_weights(errors):
    """Minimize historical squared error plus a disagreement-scaled penalty toward equal weights."""
    if errors.ndim!=2 or not len(errors) or not np.isfinite(errors).all():
        raise ValueError("Invalid prior errors")
    n,k=errors.shape
    anchor=np.full(k,1./k)
    diff=errors-errors.mean(axis=1,keepdims=True)
    penalty=np.mean(diff**2)
    if penalty<=1e-16:
        return anchor
    # For weights that sum to one, the equal-weight error is the intercept.
    gram=diff.T@diff/n+np.eye(k)*penalty
    rhs=penalty*anchor-diff.T@errors.mean(axis=1)/n
    best,loss=anchor,np.inf
    for count in range(1,k+1):
        for support in combinations(range(k),count):
            ix=list(support)
            mat=np.zeros((count+1,count+1))
            mat[:-1,:-1]=gram[np.ix_(ix,ix)]
            mat[-1,:-1]=mat[:-1,-1]=1.
            w=np.zeros(k)
            w[ix]=np.linalg.solve(mat,np.r_[rhs[ix],1.])[:-1]
            if np.min(w)<-1e-10: continue
            w=np.maximum(0.,w)
            w/=w.sum()
            score=w@gram@w-2*w@rhs
            if score<loss:
                loss,best=score,w
    if not np.isfinite(loss): raise ValueError("No feasible mixture")
    return best


def adapt(p):
    log=[]
    for fold in WINDOWS:
        past=p.fold.lt(fold)
        test=p.fold.eq(fold)
        start=p.loc[test,DATE].min()
        last=p.loc[past,"end_date"].max()
        if not test.any() or (past.any() and (pd.isna(last) or last>=start)):
            raise ValueError("Unknown outcomes at selection date")
        w=np.eye(len(MENU))[0]
        winner=w.copy()
        if past.any():
            known=past&~p.extended
            e=p.loc[known,list(MENU)].sub(p.loc[known,"actual_fisher_z"],axis=0).to_numpy()
            winner=np.eye(len(MENU))[np.argmin((e*e).mean(axis=0))]
            w=choose_weights(e)
        for key,weights in zip(UPDATE,(winner,w)):
            pred=p.loc[test,list(MENU)]@weights
            p.loc[test,key]=pred.where(~p.loc[test,"extended"],p.loc[test,"current"])
            log.append(dict(target=p.target.iat[0],model=key,fold=fold,first_test=start,last_label=last,
                            available_dates=p.loc[past,DATE].nunique(),used_rows=int((past&~p.extended).sum()),
                            **dict(zip(MENU,weights))))
    return log


def valid(p,t):
    if not p.target.eq(t).all() or p.duplicated(KEYS).any() or p[META].isna().any().any():
        raise ValueError("Invalid stock key or label")
    n=501 if H[t]==1 else 485
    if (len(p)!=30*n or p[DATE].nunique()!=n or not p[DATE].is_monotonic_increasing
            or tuple(p.fold.unique())!=WINDOWS or p.stock.nunique()!=30 or p.sector.nunique()!=5
            or not p.groupby([DATE,"sector"]).stock.nunique().eq(6).all()
            or not p.groupby(DATE).stock.nunique().eq(30).all()
            or not p.groupby("stock").sector.nunique().eq(1).all()):
        raise ValueError("Changed evaluation universe")
    if (p[DATE].min()!=pd.Timestamp("2024-07-01") or p.end_date.max()!=pd.Timestamp("2026-06-30")
            or (p[DATE]>p.end_date).any()
            or not p[DATE].dt.year.eq(p.end_date.dt.year).all()
            or not (p[DATE].dt.month.le(6)==p.end_date.dt.month.le(6)).all()):
        raise ValueError("Wrong period")
    expected_dates=pd.Series(pd.to_datetime(["2024-07-01","2025-01-02","2025-07-01","2026-01-02"]),index=WINDOWS)
    if not p.groupby("fold")[DATE].min().eq(expected_dates).all():
        raise ValueError("Unexpected half-year boundary")
    np.testing.assert_allclose(np.tanh(p.actual_fisher_z),p.actual_correlation,rtol=0,atol=1e-12)
    if set(p.columns)!=set(META+list(REFS+MODELS)) or not np.isfinite(p[list(REFS+MODELS)]).all().all():
        raise ValueError("Incomplete models")
    frozen=p.extended
    if frozen.sum()!=(1569 if H[t]==1 else 2803) or not p.loc[frozen,[*MODELS,"current"]].eq(
            p.loc[frozen,"benchmark"],axis=0).all().all():
        raise ValueError("Changed earnings protection")
    for key in HISTORY_RULES:
        np.testing.assert_array_equal(p.loc[p.sector.eq(SEMI),key],p.loc[p.sector.eq(SEMI),"combined"])


def assemble(t):
    files=[]
    def load(folder):
        f=STORE/f"{folder}/{t}.parquet"
        files.append(f)
        return pd.read_parquet(f)
    orig=load("industry")
    p=orig[META+["registered","pooled"]].copy()
    p["benchmark"]=orig["partial_local" if H[t]==1 else "partial"]
    def aligned(folder,cols=()):
        q=load(folder)
        pd.testing.assert_frame_equal(q[META],p[META],check_exact=True)
        if cols:
            p[list(cols)]=q[list(cols)]
        return q
    a=aligned("adaptation/final",ADAPT)
    b=aligned("shocks/adjust",NIGHT)
    checks=aligned("shocks/checks",HISTORY_RULES)
    long=aligned("shocks/blend")
    for z in (a.tuned,b.incumbent,checks.incumbent,long.incumbent):
        np.testing.assert_allclose(p.benchmark,z,rtol=0,atol=1e-12)
    np.testing.assert_array_equal(checks.overnight,p.combined)
    p["current"]=p[incumbent(t)]
    p["guarded_long"]=long.full_long
    aligned("selection/hybrid",HYBRID)
    p["path_lag"]=p.path_local+(p.prior_only-p.combined)
    p["path_quarter"]=p.path_local+(p.fixed25-p.combined)
    for name,parts in MIX.items():
        avg=p[list(parts)].mean(axis=1)
        p[name]=avg.where(~p.extended,p.current)
    log=adapt(p)
    macro=aligned("macro/enhanced")
    np.testing.assert_array_equal(p.current,macro.current)
    p["ppi"]=macro.augmented_ppi
    p["report_prices"]=macro.augmented_prices
    ppi=p.ppi-p.current
    prices=p.report_prices-p.current
    p["report_both"]=p.report_prices+ppi
    p["mix_ppi"]=p.mix_three+ppi
    p["mix_prices"]=p.mix_three+prices
    p["mix_both"]=p.mix_prices+ppi
    daily=STORE/"macro/enhanced/daily.parquet"
    flags=pd.read_parquet(daily).set_index(DATE)
    files.append(daily)
    for diff,field in [(ppi,"ppi_known"),(prices,"known")]:
        scope=p[DATE].map(flags[field]).eq(1)
        if not diff.loc[~scope].eq(0.).all(): raise ValueError("Report outside eligible dates")
    valid(p,t)
    return p,files,log


def main():
    files=[ROOT/"PLAN.md"]
    logs=[]
    for t in TARGETS:
        p,used,log=assemble(t)
        path=OUT/f"panel/{t}.parquet"
        common.atomic_parquet(path,p)
        files.extend([path,*used])
        logs.extend(log)
        print(t,len(p),len(MODELS),p.extended.sum(),flush=True)
    table=ROOT/"weights.csv"
    csv(table,logs)
    files.append(table)
    common.atomic_json(ROOT/"panel.json",dict(models=FAMILIES,menu=MENU,mixtures=MIX,
        reference={t:incumbent(t) for t in TARGETS},files={f.as_posix():common.sha256_file(f) for f in files}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
