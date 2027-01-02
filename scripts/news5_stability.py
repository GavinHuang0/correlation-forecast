"""Post-screen 5B tests. Vary development dates and score only identical four-group inputs."""
import argparse
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.linear_model import LogisticRegression
from scripts.news5_group_check import read_data,features
from scripts.news5_score import (G,TASKS,ROOT,REPORT,OUT,EXTRACT,partition,resample,agreement,csv,common)


def fit(x,tr,y):
    model=LogisticRegression(C=1.,class_weight="balanced",max_iter=1000).fit(features(x,tr,True)[tr],y[tr])
    return dict(center=x[tr].mean(0),scale=np.sqrt(sum(map(len,TASKS.values()))),
                classes=model.classes_,coefficients=model.coef_,intercept=model.intercept_)


def predict(x,weights):
    """Head requires the same frozen model, input fields, order handling and hidden state."""
    centered=x-weights["center"]
    a=centered/np.maximum(1e-12,np.linalg.norm(centered,axis=1,keepdims=True))*weights["scale"]
    scores=a@weights["coefficients"].T+weights["intercept"]
    scores=np.exp(scores-scores.max(axis=1,keepdims=True))
    probabilities=np.zeros((len(x),4))
    probabilities[:,weights["classes"]]=scores/scores.sum(axis=1,keepdims=True)
    return probabilities


def compare(actual,p):
    w=np.ones((1,len(actual)))
    f1,acc=agreement(actual,p.argmax(1),4,w)
    return dict(f1=f1[0],accuracy=acc[0],brier=np.square(p-np.eye(4)[actual]).sum(1).mean())


def paired_by_class(y,p,w):
    values=[]
    for c in range(4):
        tp=w@((y==c)&(p==c))
        total=w@(y==c)
        values.append(np.where(total>0,2*tp/np.maximum(total+w@(p==c),1),np.nan))
    return np.column_stack(values)


def contrasts(meta,dest):
    data=pd.read_csv(dest/"bounded_probabilities.csv",float_precision="round_trip")
    result=[]
    for (split,),table in data.groupby(["sample"]):
        models={m:x.set_index("article_id") for m,x in table.groupby("model")}
        first=models["flan_w17"]
        truth=first.actual.to_numpy()
        w=resample(meta.loc[first.index,"date"])
        col=list(TASKS[G])
        f,b={},{}
        for name,d in models.items():
            if not d.actual.equals(first.actual): raise ValueError("Unpaired estimates")
            x=d[col].to_numpy()
            scores=paired_by_class(truth,x.argmax(1),w)
            f[name]=np.nanmean(scores,axis=1)
            b[name]=w@np.square(x-np.eye(4)[truth]).sum(1)/w.sum(1)
        refnames=["flan_w17","tfidf","qwen_hidden","olmo_hidden"]
        for ref in refnames:
            for metric,values in [("f1",f),("brier",b)]:
                delta=np.column_stack([v-values[ref] for v in values.values()])
                sd=delta[1:].std(0)
                z=(delta[1:]-delta[1:].mean(0))/np.where(sd<1e-10,np.inf,sd)
                cutoff=np.quantile(np.abs(z).max(axis=1),.95)
                for j,m in enumerate(values):
                    if m==ref: continue
                    gain=delta[0,j]
                    lo,hi=np.quantile(delta[1:,j],[.025,.975])
                    result.append(dict(sample=split,model=m,metric=metric,reference=ref,delta=gain,
                                    lo=lo,hi=hi,sim_lo=gain-cutoff*sd[j],sim_hi=gain+cutoff*sd[j]))
    csv(dest/"contrasts.csv",result)


def run(preview):
    tags=["qwen","olmo"] if preview else ["qwen","olmo","emb"]
    meta,y,docs,names,vec,found=read_data(tags)
    a,b=partition(meta,"split")
    tr,te=a[found[a]],b[found[b]]
    dest=OUT/"preview" if preview else REPORT
    saved=pd.read_csv(dest/"bounded_probabilities.csv",float_precision="round_trip")
    files=[dest/"bounded_probabilities.csv",ROOT/"labels/splits.csv"]
    bydate,parts=[],[]
    probs={"flan_w17":names["flan_w17"][te].mean(1)}
    for name,x in vec.items():
        model=name+"_hidden"
        head=fit(x,tr,y)
        file=OUT/"probes"/(name+"_research.npz")
        file.parent.mkdir(exist_ok=True,parents=True)
        if not preview:
            np.savez_compressed(file,**head,labels=np.array(list(TASKS[G])),trained_ids=meta.index[tr].to_numpy(str),
                                last_training_day=meta.date.iloc[tr].max())
            files.extend([file,EXTRACT/name/"features.npz"])
            with np.load(file,allow_pickle=False) as saved_head:
                prob=predict(x[te],saved_head)
        else:
            prob=predict(x[te],head)
        before=saved[(saved.model==model)&(saved["sample"]=="split")].set_index("article_id")
        reference=before.loc[meta.index[te],list(TASKS[G])].to_numpy()
        np.testing.assert_allclose(reference,prob,rtol=0,atol=2e-6)
        np.testing.assert_array_equal(prob.argmax(1),reference.argmax(1))
        probs[model]=prob
        for date in sorted(meta.date.iloc[tr].unique()):
            keep=tr[meta.date.iloc[tr].to_numpy()!=date]
            p=predict(x[te],fit(x,keep,y))
            bydate.append(dict(model=model,omit=date,development=len(keep),**compare(y[te],p)))
    for model,p in probs.items():
        sub=meta.iloc[te]
        masks={"all":np.ones(len(te),bool),"benzinga":sub.publisher.eq("Benzinga"),
            "motley":sub.publisher.eq("The Motley Fool"),"unflagged":~sub.abstained,
            "exclude_clusters":~sub.spans_splits,"exclude_rare_reference":y[te]!=3,
            "with_visible_target_or_peer":sub.target_visible|sub.peer_visible,
            "without_visible_target_or_peer":~(sub.target_visible|sub.peer_visible)}
        for part,mask in masks.items():
            parts.append(dict(model=model,part=part,n=int(np.sum(mask)),**compare(y[te][mask],p[mask])))
    csv(dest/"stability.csv",bydate)
    csv(dest/"subsets.csv",parts)
    contrasts(meta,dest)
    if not preview:
        files.extend(dest/x for x in ["bounded.csv","bounded_classes.csv","stability.csv","subsets.csv","contrasts.csv"])
        common.atomic_json(REPORT/"stability.json",dict(latest_development_date=meta.date.iloc[tr].max(),
                           files={p.as_posix():common.sha256_file(p) for p in files}))
    print(pd.DataFrame(bydate).groupby("model").f1.agg(["min","max","count"]).round(4))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--preview",action="store_true")
    with threadpool_limits(limits=1):
        run(parser.parse_args().preview)
