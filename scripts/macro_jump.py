"""Experiment 3D. Mean market correlation, jump probability and expected excess."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import shock_detect as old
from scripts.shock_detect import DATE, START, jm, jt

OUT=jt.OUT/"macro/jump"
ROOT=jt.ROOT/"macro/jump"
DAILY=jt.OUT/"macro/daily.parquet"
CALENDAR=jt.OUT/"jumps/calendar.parquet"
HISTORY=old.OUT/"history.parquet"
KINDS=("cpi","ppi","jobs","fed")
CAL=[k+"_day" for k in KINDS]
SURPRISE=[k+"_"+metric for metric in ("z","abs") for k in KINDS]
INTER=["confirm","amplify"]
PRICES=jt.PRICE+old.NIGHT
BASE=PRICES+CAL
REACTION=["m_resp","m_early","report_signed","report_abs"]
DESIGNS={"night":PRICES,"base":BASE,"surprise":BASE+SURPRISE,
         "interact":BASE+SURPRISE+INTER,
         "response":BASE+REACTION,"response_add":BASE+REACTION+SURPRISE+INTER}
LEVEL=.15
SEVERITY_PRIOR=10


def panel(h,market,overnight,macro):
    d=old.panel(h,market,overnight)
    d=d[d[DATE]>=jt.START].reset_index(drop=True)
    d=d.merge(macro[[DATE,*CAL,*SURPRISE,*INTER]],on=DATE,how="left",validate="1:1")
    d=d.merge(overnight[[DATE,"m_resp","m_early"]],on=DATE,how="left",validate="1:1")
    d["release"]=d[CAL].max(axis=1).astype(bool)
    d["bls"]=d[CAL[:3]].max(axis=1).astype(bool)
    actual=pd.read_parquet(CALENDAR,columns=[DATE,"release_major_today"])
    d=d.merge(actual,on=DATE,how="left",validate="1:1")
    d["report_signed"]=d.release_major_today*d.m_resp
    d["report_abs"]=d.release_major_today*d.m_resp_abs
    d["excess"]=(d.actual-d.prior5-LEVEL).clip(lower=0.)
    cols=list(dict.fromkeys(sum(DESIGNS.values(),[])))
    if not np.isfinite(d[cols].to_numpy(float)).all() or not d[DATE].is_monotonic_increasing:
        raise ValueError("Incomplete or unordered predictors")
    if not d[CAL].isin([0,1]).all().all():
        raise ValueError("Invalid release flags")
    return d


def severity(x,v,event,excess,prior,cap):
    """Fit excess size on jump dates only, shrinking slopes and the event-size mean."""
    u=x[event,1:]
    y=excess[event]
    center=(y.sum()+SEVERITY_PRIOR*prior)/(len(y)+SEVERITY_PRIOR)
    if not len(y):
        return np.minimum(cap,center),center
    centered=u-u.mean(0)
    beta=np.linalg.solve(centered.T@centered+len(x)*np.eye(u.shape[1]),centered.T@(y-y.mean()))
    values=center+(v[:,1:]-u.mean(0))@beta
    return np.minimum(cap,np.maximum(0.,values)),center


def predict(train,test,cols,prior):
    """Receive only predictors for the test period. Use conditional-mean severity as a control."""
    x,v=jm.design(train,test,cols)
    y=train.actual.to_numpy()
    jump=train.event.to_numpy(bool)
    excess=train.excess.to_numpy()
    prior5=test.prior5.to_numpy()
    cap=np.maximum(1.-prior5-LEVEL,0.)
    fit,mu=jm.ridge(x,y,v)
    # Same probability procedure as the matched 2B recent component.
    order=np.searchsorted(np.sort(y-fit),prior5+LEVEL-mu)
    prob=.5*(jm.logit(x,jump.astype(float),v)+(len(y)-order+.5)/(len(y)+1))
    size,mean=severity(x,v,jump,excess,prior,cap)
    _,direct=jm.ridge(x,excess,v)
    return dict(level=mu,prob=prob,tail=prob*size,size=size,
                constant=prob*np.minimum(cap,mean),direct=np.clip(direct,0.,cap))


def fit(h,d,history,previous):
    parts,logs=[],[]
    inputs=list(dict.fromkeys(sum(DESIGNS.values(),[])))
    long=history.loc[history[DATE].lt(jt.START)&history.end_date.lt(jt.START)]
    prior=(long.actual-long.prior5-LEVEL).loc[long.event].mean()
    if not np.isfinite(prior) or prior<0:
        raise ValueError("Insufficient historical severity")
    for half in range(9,14):
        i,j=jm.split(d,half)
        train,te=d[i],d[j]
        test=te[inputs]
        window=te[[DATE,"end_date","session","fold","event","actual","prior5","excess","release","bls"]+CAL].copy()
        for case,cols in DESIGNS.items():
            for name,value in predict(train,test,cols,prior).items():
                window[name+"_"+case]=value
        mean=(train.excess.sum()+SEVERITY_PRIOR*prior)/(train.event.sum()+SEVERITY_PRIOR)
        window["size_mean"]=np.minimum(mean,np.maximum(1.-test.prior5-LEVEL,0.))
        window["tail_rate"]=train.excess.mean()
        logs.append(dict(horizon=h,fold=half,train=len(train),jumps=int(train.event.sum()),
                         first=train[DATE].min(),last_label=train.end_date.max(),
                         releases=int(train.release.sum()),test=len(te),first_test=te[DATE].min(),
                         last_test=te.end_date.max(),prior_jumps=int(long.event.sum()),prior_mean=prior,
                         last_prior_label=long.end_date.max(),shrunk_mean=mean))
        parts.append(window)
    pred=pd.concat(parts,ignore_index=True)
    if not previous[DATE].equals(pred[DATE]):
        raise ValueError("2B forecast calendar changed")
    np.testing.assert_allclose(pred.prob_night,previous.p_night,atol=1e-10,rtol=0)
    pred["prob_2b"]=previous.p
    pred["tail_2b"]=previous.p*pred.size_mean
    pred["prob_rate"]=previous.p_rate
    for name in [*DESIGNS,"2b"]:
        pred["rank_"+name],pred["alert_"+name]=old.trailing(pred["prob_"+name])
    return pred,logs


def main():
    market=pd.read_parquet(HISTORY)
    overnight=pd.read_parquet(old.PRE)
    macro=pd.read_parquet(DAILY)
    files=[DAILY,CALENDAR,HISTORY,old.PRE]
    report=[]
    for h in [1,5]:
        prev=old.OUT/f"full{h}.parquet"
        labels=old.OUT/f"labels{h}.parquet"
        d=panel(h,market,overnight,macro)
        pred,logs=fit(h,d,old.panel(h,market,overnight),pd.read_parquet(prev))
        report.extend(logs)
        use=pred[DATE].ge(START)
        test=pred.loc[use].reset_index(drop=True)
        expected=pd.read_parquet(labels)
        pd.testing.assert_frame_equal(test[expected.columns],expected,check_exact=True)
        if not np.isfinite(test.select_dtypes("number").to_numpy()).all():
            raise ValueError("Incomplete test forecasts")
        files.extend([prev,labels])
        for name,values in [("full",pred),("h",test)]:
            path=OUT/f"{name}{h}.parquet"
            jt.common.atomic_parquet(path,values)
            files.append(path)
        print(h,len(test),test.release.sum(),test.event.sum(),flush=True)
    jt.csv(ROOT/"fits.csv",report)
    files.append(ROOT/"fits.csv")
    jt.common.atomic_json(ROOT/"models.json",dict(inputs=DESIGNS,
                    files={p.as_posix():jt.common.sha256_file(p) for p in files}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
