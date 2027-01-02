"""Matched market forecast comparisons including rare jump severity and timing."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits

from scripts import forecast_evidence as ev
from scripts.shock_detect_scores import episodes
from scripts.macro_jump import ROOT, OUT, DATE, CAL, DESIGNS, LEVEL, jt

PAIRS=[("base","night"),("surprise","base"),("interact","surprise"),("interact","base"),
       ("response_add","response")]
OUTCOMES={"level":"actual","prob":"event","tail":"excess","size":"excess"}


def comparisons(kind):
    pairs=PAIRS.copy()
    if kind in ("prob","tail"):
        pairs.extend([(model,b) for model in ("base","surprise","interact") for b in ("2b","rate")])
    if kind=="tail":
        for name in ["base","surprise","interact"]:
            pairs.extend([(name,"constant_"+name),("direct_"+name,name)])
        pairs.extend([("direct_surprise","direct_base"),("direct_interact","direct_base")])
    if kind=="size":
        pairs.extend([(name,"mean") for name in ["base","surprise","interact"]])
    return pairs


def measures(d,kind):
    y=d[OUTCOMES[kind]].astype(float).to_numpy()
    cols=[k for k in d if k.startswith(kind+"_")]
    preds=d[cols].rename(columns=lambda x:x.removeprefix(kind+"_"))
    if kind=="tail":
        for name in ("base","surprise","interact"):
            preds["constant_"+name]=d["constant_"+name]
            preds["direct_"+name]=d["direct_"+name]
    err=preds.sub(y,axis=0)
    if not np.isfinite(err).all().all():
        raise ValueError("Missing comparative forecasts")
    return preds,err


def masks(d):
    result={"all":d.event.notna(),"jump":d.event,"ordinary":~d.event,"report":d.release,
            "other":~d.release,"report_jump":d.release&d.event,"report_ordinary":d.release&~d.event,
            "spring":d[DATE].between("2025-03-24","2025-04-11"),
            "omit_spring":~d[DATE].between("2025-03-24","2025-04-11"),"omit_25H1":d.fold.ne(11)}
    result.update({k:d[k].eq(1) for k in CAL})
    result.update({f"fold_{f}":d.fold.eq(f) for f in d.fold.unique()})
    if not d.end_date.equals(d[DATE]):
        result.update({f"offset_{k}":d.session.mod(5).eq(k) for k in range(5)})
    return result


def reports(h,d,kind):
    pred,err=measures(d,kind)
    loss=err.pow(2)
    records=[]
    for key,ok in masks(d).items():
        if kind=="size":
            ok=ok&d.event
        if not ok.any():
            continue
        y=d.loc[ok,OUTCOMES[kind]].astype(float)
        records.append(pd.DataFrame(dict(horizon=h,measure=kind,part=key,dates=len(y),
                           jumps=int(d.loc[ok,"event"].sum()),model=pred.columns,
                           mse=loss[ok].mean().values,bias=err[ok].mean().values,
                           mae=err[ok].abs().mean().values,observed=y.mean(),prediction=pred[ok].mean().values)))
    return pd.concat(records,ignore_index=True)


def evidence(h,d,kind):
    _,err=measures(d,kind)
    loss=err.pow(2)
    if kind=="size":
        loss.loc[~d.event]=0.
    pairs=comparisons(kind)
    i,j=[loss.columns.get_indexer(keys) for keys in zip(*pairs)]
    if (i<0).any() or (j<0).any():
        raise ValueError("Missing comparison")
    def change(x):
        numer,denom=x[...,i],x[...,j]
        return np.divide(100*(denom-numer),denom,out=np.full_like(denom,np.nan),where=denom>0.)
    sizes=tuple(d.groupby("fold").size())
    point=change(loss.sum().to_numpy())
    def resample(k):
        draws=change(ev.weights(sizes,k)@loss.to_numpy())
        return draws[np.isfinite(draws).all(axis=1)]
    short,long=resample(10),resample(20)
    lo,hi=np.percentile(short,[2.5,97.5],axis=0)
    l20,h20=np.percentile(long,[2.5,97.5],axis=0)
    a,b=ev.simultaneous(point,short)
    by=change(loss.groupby(d.fold).sum().to_numpy())
    values={k:change(loss.loc[ix].sum().to_numpy()) for k,ix in masks(d).items() if ix.any()}
    np.testing.assert_allclose(values.pop("all"),point,atol=1e-8)
    return pd.DataFrame(dict(horizon=h,measure=kind,model=loss.columns[i],reference=loss.columns[j],
                              gain=point,lo=lo,hi=hi,lo20=l20,hi20=h20,sim_lo=a,sim_hi=b,
                              n10=len(short),n20=len(long),wins=(by>0.).sum(axis=0),
                              eligible_halves=np.isfinite(by).sum(axis=0),**values))


def alerts(h,d,one):
    groups=episodes(d,one,h)
    result,events=[],[]
    for name in [*DESIGNS,"2b"]:
        rank=d["rank_"+name]
        y=d.event
        flag=d["alert_"+name]
        hit=(flag&y).sum()
        detail=[]
        for ix,leads,meta in groups:
            detail.append(dict(**meta,model=name,any_hit=int(flag.loc[ix].any()),
                              first_hit=int(flag.loc[ix[0]]),early=int(flag.loc[leads].any()),
                              first_score=d.loc[ix[0],"prob_"+name],first_rank=rank.loc[ix[0]]))
        result.append(dict(horizon=h,model=name,auc=roc_auc_score(y,d["prob_"+name]),
                           rank_auc=roc_auc_score(y,rank),rank_ap=average_precision_score(y,rank),
                           jumps=int(y.sum()),hits=int(hit),false_alarms=int((flag&~y).sum()),
                           precision=hit/max(1,flag.sum()),recall=hit/y.sum(),episodes=len(detail),
                           **pd.DataFrame(detail)[["first_hit","any_hit","lead_possible","early"]].sum().to_dict()))
        events.extend(detail)
    return pd.DataFrame(result),pd.DataFrame(events)


def main():
    files=[OUT/f"h{h}.parquet" for h in [1,5]]
    results={k:[] for k in ("metrics","scores","alerts","episodes")}
    one=pd.read_parquet(files[0])
    for h,path in zip([1,5],files):
        d=pd.read_parquet(path)
        np.testing.assert_allclose(d.excess,(d.actual-d.prior5-LEVEL).clip(lower=0.),rtol=0,atol=1e-12)
        for kind in OUTCOMES:
            results["metrics"].append(reports(h,d,kind))
            results["scores"].append(evidence(h,d,kind))
        a,b=alerts(h,d,one)
        results["alerts"].append(a)
        results["episodes"].append(b)
    for name,parts in results.items():
        df=pd.concat(parts,ignore_index=True)
        path=ROOT/(name+".csv")
        jt.csv(path,df)
        files.append(path)
        if name=="scores":
            show=df.loc[df.reference.eq("base"),["horizon","measure","model","gain","lo","hi","wins","jump","report"]]
            print(show.round(3).to_string(index=False))
    jt.common.atomic_json(ROOT/"evidence.json",dict(files={p.as_posix():jt.common.sha256_file(p) for p in files}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
