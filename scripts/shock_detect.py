"""2B. Direct jump probabilities at the morning forecast cutoff."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import jump_models as jm
from scripts.shock_detect_history import ROOT,OUT,DATE,jt

PRE=OUT.parent/"features/market.parquet"
NIGHT=["m_abs","m_down","m_resp_abs","m_path","m_breadth","m_common","m_disp","m_fund_disp","m_align"]
START=pd.Timestamp("2024-07-01")
MODELS=("primary","lag","recent","gap","night","simple","long_logit","long_tail",
        "night_logit","night_tail","old_price","old_pre","old_logit","old_prelogit","rate")
SUFFIX={k:("_"+k if k!="primary" else "") for k in MODELS}


def trailing(z,n=63):
    """Midrank against the last n predictions. Ties at the alert threshold do not qualify."""
    z=np.asarray(z,float)
    if len(z)<=n or not np.isfinite(z).all():
        raise ValueError("Insufficient forecast history")
    blocks=np.lib.stride_tricks.sliding_window_view(z,n+1)
    ref,current=blocks[:,:-1],blocks[:,-1:]
    rank=((ref<current).mean(1)+.5*(ref==current).mean(1))
    threshold=np.quantile(ref,.90,axis=1)
    return np.r_[np.full(n,np.nan),rank],np.r_[np.zeros(n,dtype=bool),current[:,0]>threshold]


def panel(h,market,overnight):
    d=market.copy()
    d["session"]=np.arange(len(d))
    d["end_date"]=d[DATE].shift(1-h)
    d["fold"]=jt.half(pd.DatetimeIndex(d[DATE]))-4039
    d["actual"]=d["actual"+str(h)]
    d["event"]=d.actual.sub(d.prior5).ge(.15)
    d=d.merge(overnight[[DATE]+NIGHT],on=DATE,how="left",validate="1:1")
    d=d[d.fold.eq(d.fold.shift(1-h))].dropna(subset=jt.PRICE+["actual"]).reset_index(drop=True)
    return d


def forecast(tr,te,cols):
    """Fit transformations only to completed training dates in this half's refit."""
    center=tr[cols].median().fillna(0.)
    x,v=jm.design(tr[cols].fillna(center),te[cols].fillna(center),cols)
    binary=jm.logit(x,tr.event.to_numpy(float),v)
    y=tr.actual.to_numpy()
    fit,mu=jm.ridge(x,y,v)
    rank=np.searchsorted(np.sort(y-fit),te.prior5.to_numpy()+.15-mu)
    tail=(len(y)-rank+.5)/(len(y)+1)
    return binary,tail


def fit(d,h):
    outputs,records=[],[]
    for fold in range(9,14):
        tr,test=jm.split(d,fold)
        te=d[test]
        old=d[tr]
        recent=old[old[DATE]>=jt.START]
        preds={}
        for case,train,cols in (("lag",old,jt.PRICE),("recent",recent,jt.PRICE),
                                 ("night",recent,jt.PRICE+NIGHT),("gap",recent,jt.PRICE+["m_abs"])):
            direct,tail=forecast(train,te,cols)
            preds[case]=.5*(direct+tail)
            if case in ("lag","night"):
                tag="long" if case=="lag" else "night"
                preds[tag+"_logit"],preds[tag+"_tail"]=direct,tail
            records.append(dict(horizon=h,fold=fold,model=case,first=train[DATE].min(),
                                last=train.end_date.max(),test_start=te[DATE].min(),test_end=te.end_date.max(),
                                train=len(train),training_jumps=int(train.event.sum()),test=len(te),
                                missing_predictors=int(train[cols].isna().sum().sum())))
        preds["primary"]=.5*(preds["lag"]+preds["night"])
        preds["simple"]=.5*(preds["lag"]+preds["recent"])
        preds["rate"]=np.full(len(te),(old.event.sum()+.5)/(len(old)+1))
        sub=te[[DATE,"end_date","session","fold","event","actual","prior5","m_abs"]].copy()
        outputs.append(sub.join(pd.DataFrame(preds,index=te.index)))
    return pd.concat(outputs,ignore_index=True), records


def run_one(h,market,overnight):
    d=panel(h,market,overnight)
    pred,logs=fit(d,h)
    prev=jt.OUTPUT/f"alarms{h}.parquet"
    saved=pd.read_parquet(prev)
    if not saved[DATE].equals(pred[DATE]) or not np.array_equal(pred.event,saved.jump_event):
        raise ValueError("Original alarm series changed")
    for k,name in dict(old_price="tail_price",old_pre="tail_reaction",old_logit="jump_price",
                       old_prelogit="jump_reaction").items():
        pred[k]=saved[name]
    out=pred[[DATE]].copy()
    for case,suffix in SUFFIX.items():
        out["p"+suffix]=pred[case]
        out["rank"+suffix],out["alert"+suffix]=trailing(pred[case])
    out["rank_abs"],out["alert_abs"]=trailing(pred.m_abs)
    path=OUT/f"h{h}.parquet"
    warm=OUT/f"full{h}.parquet"
    evalset=out.loc[out[DATE]>=START].reset_index(drop=True)
    test=pred.loc[pred[DATE]>=START].reset_index(drop=True)
    source=jt.OUT/f"extension/final/t{1 if h==1 else 2}_etf.parquet"
    baseline=pd.read_parquet(source,columns=[DATE,"end_date","jump"]).drop_duplicates().reset_index(drop=True)
    pd.testing.assert_frame_equal(baseline,test[[DATE,"end_date","event"]].rename(columns={"event":"jump"}))
    if evalset.isna().any().any() or not evalset.iloc[:,1:].astype(float).apply(lambda x:x.between(0,1)).all().all():
        raise ValueError("Invalid morning signals")
    jt.common.atomic_parquet(path,evalset)
    jt.common.atomic_parquet(warm,out)
    actual=OUT/f"labels{h}.parquet"
    jt.common.atomic_parquet(actual,test[[DATE,"session","fold","event","end_date","actual","prior5"]])
    print(h,len(test),int(test.event.sum()),int(evalset.alert.sum()),flush=True)
    return logs,[source,prev,path,warm,actual]


def main():
    hist=OUT/"history.parquet"
    files=[hist,PRE]
    data=pd.read_parquet(hist)
    market=pd.read_parquet(PRE)
    if not np.array_equal(market[DATE],data.loc[data[DATE]>=jt.START,DATE]):
        raise ValueError("Different market panel dates")
    logs=[]
    for h in (1,5):
        detail,paths=run_one(h,data,market)
        logs.extend(detail)
        files.extend(paths)
    jt.csv(ROOT/"fits.csv",logs)
    files.append(ROOT/"fits.csv")
    jt.common.atomic_json(ROOT/"models.json",dict(night=NIGHT,price=jt.PRICE,
                        files={p.as_posix():jt.common.sha256_file(p) for p in files}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
