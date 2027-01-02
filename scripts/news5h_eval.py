"""Estimate and compare 5H residual corrections on the unchanged four v1 forecast grids."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import news5g_eval as g, news5h_features as f
from scripts.forecast_transfer import common, csv

ROOT,OUT,KEY = f.ROOT,f.OUT,f.KEY


def inputs():
    manifest = json.loads((ROOT/"inputs.json").read_bytes())
    for name,sig in manifest["files"].items():
        if common.sha256_file(Path(name)) != sig:
            raise ValueError("Changed 5H input "+name)
    x = pd.read_parquet(OUT/"features.parquet")
    sets = json.loads((OUT/"sets.json").read_bytes())
    if f.validate_grid(x[KEY])!=501:
        raise ValueError("Universe changed")
    allowed=set(x)-set(KEY)
    for key,cols in sets.items():
        if not cols or not set(cols)<=allowed or len(set(cols))!=len(cols):
            raise ValueError("Invalid design "+key)
    if not np.isfinite(x[list(allowed)].to_numpy()).all():
        raise ValueError("Missing feature")
    return x,sets


def comparisons(sets):
    pairs={"v1":[(name,"v1") for name in sets],"intensity":[],"breadth":[],"timing":[],
           "components":[],"controls":[],"weighting":[],"sensitivity":[]}
    for tag in f.TAGS:
        name=tag+"_"
        for a,b in [("relative","levels"),("scaled","relative"),("relative","absolute")]:
            pairs["intensity"].append((name+a,name+b))
        for a,b in [("combined","relative"),("combined","breadth"),("breadth","reach"),
                    ("breadth","peer"),("breadth","relative")]:
            pairs["breadth"].append((name+a,name+b))
        for group in ("","relative_","breadth_","common_","industry_","stock_","market_","reach_","peer_"):
            now,lag,joint=(name+group[:-1] if group else name+"combined"),name+group+"lag",name+group+"joint"
            family="timing" if group in ("","relative_","breadth_") else "components"
            pairs[family].extend([(now,lag),(joint,lag),(joint,now)])
        for a,b in [("combined","wrong"),("combined","past"),("joint","lag_wrong"),("joint","lag_past")]:
            pairs["controls"].append((name+a,name+b))
        if tag!="direct":
            pairs["weighting"].extend((name+k,"direct_"+k) for k in ("relative","breadth","combined","joint"))
    for tag in f.PRIMARY:
        for check in ("early0845","early0800","exact","unfiltered"):
            name=tag+"_"
            prefix=check+"_"+name
            if prefix+"combined" in sets:
                pairs["sensitivity"].extend([(prefix+"combined",name+"combined"),(prefix+"joint",name+"joint"),
                         (prefix+"combined",prefix+"lag"),(prefix+"joint",prefix+"lag")])
    for key,blocks in pairs.items():
        if len(set(blocks))!=len(blocks) or any(a not in sets or b not in {*sets,"v1"} or a==b for a,b in blocks):
            raise ValueError("Bad comparison in "+key)
    return pairs


def target_grid(x,target):
    p=g.panel(target)
    indices=pd.MultiIndex.from_frame(x[KEY]).get_indexer(pd.MultiIndex.from_frame(p[KEY]))
    if (indices<0).any() or len(np.unique(indices))!=len(p) or (np.diff(indices)<=0).any():
        raise ValueError("Incomplete or unordered forecast inputs")
    # Both time variants require 63 observations before yesterday on the *exchange* calendar.
    start=x.forecast_date.drop_duplicates().iloc[f.START]
    keep=p.forecast_date.ge(start).to_numpy()
    return p,indices,keep


def monthly_plan(p,keep,omit=False):
    """Precompute monthly masks once per target. Label completion is required on training rows."""
    days=p.forecast_date.to_numpy()
    ends=p.end_date.to_numpy()
    allowed=~p.protected.to_numpy() & keep
    trainable=allowed & (~g.spring(p).to_numpy() if omit else True)
    months=p.forecast_date.dt.to_period("M")
    plan=[]
    logs=[]
    for month in months.unique():
        use=months.eq(month).to_numpy()
        first=days[use].min()
        tr=np.flatnonzero(trainable & (ends<first))
        te=np.flatnonzero(allowed & use)
        n=len(np.unique(days[tr]))
        ready=n>=g.WARMUP
        if ready:
            if ends[tr].max()>=first or (omit and g.spring(p).iloc[tr].any()):
                raise ValueError("Training overlap")
            plan.append((tr,te))
        logs.append(dict(month=str(month),first_test=pd.Timestamp(first),last_label=pd.Timestamp(ends[tr].max()) if len(tr) else pd.NaT,
                    train_rows=len(tr),train_dates=n,ready=ready,eligible=len(te),scored=len(te) if ready else 0))
    return plan,pd.DataFrame(logs)


def correction(x,y,plan):
    if x.ndim!=2 or len(x)!=len(y) or not np.isfinite(x).all():
        raise ValueError("Incomplete correction inputs")
    delta=np.zeros(len(x))
    for tr,te in plan:
        if len(te):
            delta[te]=np.clip(.5*g.shift(x[tr],y[tr,None],x[te])[:,0],-g.CAP,g.CAP)
    return delta


def fit(p,x,sets,keep,omit):
    plan,log=monthly_plan(p,keep,omit)
    if not plan:raise ValueError("No active periods")
    y=(p.actual_fisher_z-p.benchmark_z).to_numpy()
    base=p.benchmark_z.to_numpy()
    predictions={}
    inactive=(p.protected | p.forecast_date.lt(log.loc[log.ready,"first_test"].min())).to_numpy()
    for name,cols in sets.items():
        a=x[cols].to_numpy(dtype=float)
        delta=correction(a,y,plan)
        if (delta[inactive]!=0).any() or not np.isfinite(delta).all():
            raise ValueError("Changed protected or unavailable forecasts")
        if name in ("direct_joint","hybrid_combined"):
            # Cross-check the accelerated schedule using the 5G estimator itself.
            check,_=g.walk(p.loc[keep].reset_index(drop=True),a[keep],exclude_spring=omit)
            np.testing.assert_allclose(delta[keep],np.clip(.5*check,-g.CAP,g.CAP),atol=1.e-12,rtol=0)
        predictions[name]=base+delta
    table=pd.DataFrame(predictions)
    table["v1"]=base
    return table,log


def run_target(target,x,sets,groups):
    p,indices,keep=target_grid(x,target)
    aligned=x.iloc[indices].reset_index(drop=True)
    regular,logs=fit(p,aligned,sets,keep,False)
    refit,altlogs=fit(p,aligned,sets,keep,True)
    first=logs.loc[logs.ready,"first_test"].min()
    masks=g.cohorts(p,aligned.direct_level_issuer.eq(0),p.forecast_date.ge(first))
    masks["no_issuer"]=masks.pop("no_news")
    masks["issuer"]=masks.pop("with_news")
    segments=g.segments(p,regular,masks)
    scores,metrics=[],[]
    for sample in ("all","active","after_march","refit_ex_spring"):
        omit=sample=="refit_ex_spring"
        use=masks["ex_spring"] if omit else masks[sample]
        panel=refit if omit else regular
        sc,met=g.compare(p.loc[use],panel.loc[use],groups,sample)
        scores.append(sc)
        metrics.append(met)
    ids=p[[*g.frozen.KEY,"end_date","protected"]]
    skip=g.spring(p)
    refit=refit.drop(columns="v1").where(~skip,axis=0).add_prefix("refit_ex_spring__")
    predictions=pd.concat([ids,regular,refit],axis=1)
    fits=pd.concat([logs.assign(refit=False),altlogs.assign(refit=True)]).assign(target=target)
    output=dict(scores=pd.concat(scores),metrics=pd.concat(metrics),segments=segments,fits=fits)
    print(target,len(p),first.date(),int(masks["active"].sum()/30),"active mornings",len(sets),"designs",flush=True)
    return predictions,output


def main():
    x,sets=inputs()
    groups=comparisons(sets)
    tables={}
    preds=[]
    for target in g.frozen.CHOICES:
        pred,data=run_target(target,x,sets,groups)
        preds.append(pred)
        for key,d in data.items():tables.setdefault(key,[]).append(d)
    archive=pd.concat(preds,ignore_index=True)
    if len(archive)!=59160 or archive.protected.sum()!=8744 or archive.duplicated(g.frozen.KEY).any():
        raise ValueError("Wrong scored grid")
    common.atomic_parquet(OUT/"predictions.parquet",archive)
    for name,frames in tables.items():
        csv(ROOT/(name+".csv"),pd.concat(frames,ignore_index=True))
    print("Completed",len(archive),"forecast rows")


if __name__=="__main__":
    with threadpool_limits(limits=1):main()
