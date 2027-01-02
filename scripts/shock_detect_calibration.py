"""Exploratory 2B calibration using only prior completed out-of-sample labels."""
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.shock_detect import panel, trailing, ROOT, OUT, PRE, DATE, START, jt
from scripts.shock_detect_scores import prior, ev, episodes


def adjust(full,history,h,window=252,prior_count=126):
    """Shrink the estimated trailing odds adjustment toward one."""
    rec=[]
    d=history.merge(full[[DATE,"p"]],on=DATE,how="left",validate="1:1")
    end=d.session+h-1
    for row in d[d.p.notna()].itertuples():
        valid=d.loc[(end>=row.session-window)&(end<row.session)]
        done=valid[valid.p.notna()]
        if valid.empty or valid.end_date.max()>=row.forecast_date:
            raise ValueError("No completed history")
        # Half-event smoothing for a stand-alone moving historical frequency.
        rate=(valid.event.sum()+.5)/(len(valid)+1)
        shift=0.
        if len(done):
            expected=done.p.mean()
            observed=(done.event.sum()+prior_count*expected)/(len(done)+prior_count)
            shift=logit(observed)-logit(expected)
        rec.append(dict(forecast_date=row.forecast_date,horizon=h,session=row.session,
                        rate_count=len(valid),trailing=rate,prior_count=len(done),
                        first_oos=done.end_date.min(),last_oos=done.end_date.max(),
                        shift=shift,calibrated=expit(logit(row.p)+shift)))
    out=pd.DataFrame(rec)
    if not np.array_equal(out[DATE],full[DATE]):
        raise ValueError("Different evaluation dates")
    return out


def evaluate(h,one):
    f=OUT/f"full{h}.parquet"
    src=OUT/"history.parquet"
    label=OUT/f"labels{h}.parquet"
    full=pd.read_parquet(f)
    hist=panel(h,pd.read_parquet(src),pd.read_parquet(PRE))
    out=adjust(full,hist,h)
    out["original"]=full.p
    out["long_rate"]=full.p_rate
    save=OUT/f"online{h}.parquet"
    jt.common.atomic_parquet(save,out)
    labels=pd.read_parquet(label)
    d=labels.merge(out,on=[DATE,"session"],how="left",validate="1:1")
    if not d.last_oos.lt(d[DATE]).all() or not np.array_equal(out.loc[out[DATE]>=START,DATE],d[DATE]):
        raise ValueError("Unsafe calibration cutoff")
    y=d.event.astype(float)
    cases=episodes(d,one,h)
    rows=[]
    models=["calibrated","original","long_rate","trailing"]
    loss=d[models].sub(y,axis=0).pow(2)
    sizes=tuple(d.groupby("fold").size())
    boot=ev.weights(sizes)@loss.to_numpy()
    long=ev.weights(sizes,20)@loss.to_numpy()
    for j,model in enumerate(models):
        mask=out[DATE]>=START
        flag=trailing(out[model])[1][mask.to_numpy()]
        for sample,keep in {"all":y.notna(),"omit_2025H1":d.fold.ne(11),
                            "spring":d[DATE].between("2025-03-24","2025-04-11"),
                            **{f"fold_{i}":d.fold.eq(i) for i in sorted(d.fold.unique())}}.items():
            p=d.loc[keep,model]
            events=y[keep]
            score=loss.loc[keep,model].mean()
            record=dict(horizon=h,model=model,sample=sample,dates=len(events),jumps=int(events.sum()),
                        predicted=p.mean(),actual=events.mean(),brier=score,
                        calibration_gain=100*(1-loss.loc[keep,"calibrated"].mean()/score),
                        auc=roc_auc_score(events,p) if events.nunique()>1 else np.nan,
                        **prior.alerts(events.astype(int),flag[keep]))
            if sample=="all":
                lo,hi=np.percentile(100*(1-boot[:,0]/boot[:,j]),[2.5,97.5])
                l20,h20=np.percentile(100*(1-long[:,0]/long[:,j]),[2.5,97.5])
                record.update(lo=lo,hi=hi,lo20=l20,hi20=h20,
                              first=sum(flag[idx[0]] for idx,_,_ in cases),
                              early=sum(flag[advance].any() for _,advance,_ in cases))
            rows.append(record)
    return rows,[f,src,label,PRE,save]


def main():
    base=OUT/"labels1.parquet"
    files=[base]
    one=pd.read_parquet(base)
    entries=[]
    for h in (1,5):
        records,paths=evaluate(h,one)
        files.extend(paths)
        entries.extend(records)
    scores=pd.DataFrame(entries)
    target=ROOT/"online.csv"
    jt.csv(target,scores)
    files.append(target)
    jt.common.atomic_json(ROOT/"online.json",dict(files={p.as_posix():jt.common.sha256_file(p) for p in files}))
    print(scores[scores["sample"].isin(["all","spring"])].round(4).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
