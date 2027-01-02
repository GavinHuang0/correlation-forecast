"""5E. Score the locked chronological comparison and its named sensitivity samples."""
import argparse
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.news5e_fit import (Path,REPORT,DEST,ROOT,CODES,CORE,DEV,common,csv,old,infer)
from scripts.news5_score import agreement

REPEATS=2000
SEED=5105


def probability(d,field,raw=False):
    k=len(CODES[field])
    p=d[[("raw" if raw else "p")+str(i) for i in range(k)]].to_numpy()
    if not np.isfinite(p).all() or p.min()<0:raise ValueError("Bad probabilities")
    np.testing.assert_allclose(p.sum(1),1.,rtol=0,atol=1e-8)
    return p


def cases(d,field):
    y=d.actual.to_numpy(dtype=int)
    p=probability(d,field)
    if field=="relation":
        yield "same_event",np.minimum(y,1),np.column_stack([p[:,0],1-p[:,0]])
        match=y>0
        # Conditional task among linked reports. Equal probabilities if no mass on either.
        mass=p[match,1:].sum(1,keepdims=True)
        rel=np.divide(p[match,1:],mass,out=np.full_like(p[match,1:],.5),where=mass>0)
        yield "repeat_given_link",y[match]-1,rel
        yield "repeat", (y==2).astype(int),np.column_stack([1-p[:,2],p[:,2]])
    elif field=="status":
        yield "fact",(y==0).astype(int),np.column_stack([1-p[:,0],p[:,0]])
    elif field=="scope":
        yield "market",(y==2).astype(int),np.column_stack([1-p[:,2],p[:,2]])


def components(ids):
    keys,groups=pd.factorize(ids,sort=True)
    k=len(groups)
    w=np.random.default_rng(SEED).multinomial(k,np.full(k,1/k),size=REPEATS)
    return np.vstack([np.ones(len(ids)),w[:,keys]])


def measure(y,p,w=None):
    if w is None: w=np.ones((1,len(y)))
    truth=np.eye(p.shape[1])[y]
    f1,acc=agreement(y,p.argmax(1),p.shape[1],w)
    b=(w@np.square(truth-p).sum(1))/w.sum(1)
    return np.stack([f1,acc,b],axis=1)


def summary(y,p):
    scores=measure(y,p)[0]
    pred=p.argmax(1)
    info=dict(n=len(y),supported=len(np.unique(y)),f1=scores[0],accuracy=scores[1],brier=scores[2])
    if p.shape[1]==2:
        tp=int(((pred==1)&(y==1)).sum())
        pos=int(y.sum())
        calls=int(pred.sum())
        info.update(positive=pos,calls=calls,hits=tp,precision=tp/calls if calls else None,
                    recall=tp/pos if pos else None,positive_f1=2*tp/max(1,calls+pos))
    return info


def options(d):
    first=d[d.scheme.eq("primary") & d.primary]
    yield "primary",first
    yield "all_later",d[d.scheme=="primary"]
    yield "strict",d[d.scheme=="strict"]
    yield "general",first[first.stratum=="uniform"]
    yield "all_general",d[(d.scheme=="primary")&d.stratum.eq("uniform")]
    yield "context",first[first.context_id.ne("")]
    for name,part in first.groupby("publisher"):
        yield name,part


def compare(collection,ref,metrics,field,source):
    if ref not in collection:return []
    out=[]
    for model,v in collection.items():
        if model==ref:continue
        shift=v-collection[ref]
        for j,name in enumerate(metrics):
            lo,hi=np.quantile(shift[1:,j],[.025,.975])
            out.append(dict(sample=source,field=field,metric=name,model=model,reference=ref,
                            delta=shift[0,j],lo=lo,hi=hi))
    return out


def main(preview=False):
    report=DEST/"preview" if preview else REPORT
    path=DEST/("preview.parquet" if preview else "scores.parquet")
    ledger=pd.read_parquet(path)
    if ledger.duplicated(["scheme","field","model","key"]).any(): raise ValueError("Duplicate output")
    tables={"metrics":[],"breakdown":[],"secondary":[],"abstention":[],"contrasts":[],"matched":[]}
    core={}
    core_keys=None
    legacy=pd.read_csv(report/"legacy.csv")
    if legacy.uid.duplicated().any():raise ValueError("Duplicate W17")
    for name,sub in options(ledger):
        for field,block in sub.groupby("field"):
            bootstrap={}
            matched={}
            expected=None
            for model,part in block.groupby("model"):
                d=part.sort_values("key").reset_index(drop=True)
                if expected is None:
                    expected=d[["key","actual","component"]]
                    if name=="primary":
                        weights=components(d.component)
                        if field in CORE:
                            if core_keys is None: core_keys=d.key
                            if not core_keys.equals(d.key): raise ValueError("Unpaired fields")
                pd.testing.assert_frame_equal(d[["key","actual","component"]],expected)
                y=d.actual.to_numpy(dtype=int)
                p=probability(d,field)
                raw=probability(d,field,True)
                ident=dict(sample=name,field=field,model=model)
                metric=summary(y,p)
                metric.update(unscaled_brier=measure(y,raw)[0,2],temperature=d.temperature.iloc[0])
                tables["metrics"].append(dict(**ident,**metric))
                if name in ["primary","general","strict","all_later"]:
                    for subname,tgt,prob in cases(d,field):
                        if len(tgt):tables["secondary"].append(dict(sample=name,field=subname,model=model,**summary(tgt,prob)))
                if name!="primary": continue
                bootstrap[model]=measure(y,p,weights)
                if field in CORE:
                    core.setdefault(model,[]).append(bootstrap[model])
                keep=p.max(1)>=.7
                positive=y==1
                tables["abstention"].append(dict(**ident,total=len(d),retained=int(keep.sum()),
                    coverage=keep.mean(),all_accuracy=metric["accuracy"],
                    selective_accuracy=(p.argmax(1)[keep]==y[keep]).mean() if keep.any() else None,
                    correct_share=(keep & (p.argmax(1)==y)).mean(),
                    positives_kept=int((keep & positive).sum()) if p.shape[1]==2 else None))
                for i,c in enumerate(CODES[field]):
                    tp=int(((p.argmax(1)==i)&(y==i)).sum())
                    sup=int((y==i).sum())
                    calls=int((p.argmax(1)==i).sum())
                    tables["breakdown"].append(dict(field=field,model=model,label=c,support=sup,calls=calls,hits=tp,
                            precision=tp/max(calls,1),recall=tp/max(sup,1),f1=2*tp/max(sup+calls,1)))
                if field=="event":
                    # Independent identical-input comparison with the unmodified W17 scores.
                    base=legacy.set_index("uid").sort_index()
                    later=d.set_index("uid").loc[base.index]
                    np.testing.assert_array_equal(base.actual,later.actual)
                    w=components(later.component)
                    for tag,frame in [("flan_w17",base),(model,later)]:
                        if tag in matched:continue
                        pp=probability(frame,field)
                        matched[tag]=measure(base.actual.to_numpy(),pp,w)
                        raw_p=pp if tag=="flan_w17" else probability(frame,field,True)
                        tables["matched"].append(dict(model=tag,
                            unscaled_brier=measure(base.actual.to_numpy(),raw_p)[0,2],**summary(base.actual.to_numpy(),pp)))
            if name=="primary":
                for ref in ["words","flan","qwen","emb","structure","all_mentions"]:
                    tables["contrasts"].extend(compare(bootstrap,ref,("f1","accuracy","brier"),field,name))
                if matched:
                    tables["contrasts"].extend(compare(matched,"flan_w17",("f1","accuracy","brier"),field,"w17"))
    means={k:np.mean(stack,axis=0) for k,stack in core.items() if len(stack)==len(CORE)}
    for ref in ["words","flan","qwen","emb","olmo"]:
        tables["contrasts"].extend(compare(means,ref,("f1","accuracy","brier"),"mean","primary"))
    metrics=pd.DataFrame(tables["metrics"])
    averages=metrics[metrics.field.isin(CORE)].groupby(["sample","model"]).filter(lambda x:len(x)==3)
    tables["core"]=averages.groupby(["sample","model"])[["n","f1","accuracy","brier","unscaled_brier"]].mean().reset_index()
    files=[report/"folds.csv",report/"runtime.csv",report/"legacy.csv",path]
    for table,records in tables.items():
        f=report/f"{table}.csv"
        csv(f,records)
        files.append(f)
    compact=ledger[ledger.primary & ledger.scheme.eq("primary")][["field","model","key","actual",*[f"p{i}" for i in range(5)]]]
    f=report/"probabilities.csv"
    common.atomic_text(f,compact.to_csv(index=False,lineterminator="\n",float_format="%.17g"))
    files.append(f)
    print(tables["core"].query("sample=='primary'").round(4).to_string(index=False))
    print(pd.DataFrame(tables["matched"]).round(4).to_string(index=False))
    if preview:return
    tags=list(infer.TAGS)
    files+=[REPORT/"PLAN.md",ROOT/"audit.json",ROOT/"sample.json",ROOT/"labels.csv",ROOT/"partition.csv",infer.PROMPTS]
    files+=[Path(f"scripts/news5e_{x}.py") for x in ("prepare","infer","fit","score")]
    for tag in tags:
        files.append(DEST/tag/"meta.json")
        files.extend(DEST/tag/(q+".npz") for q in infer.QUESTIONS)
    files.extend([old.CORPUS/f for f in ("predictions.jsonl","selected_articles.jsonl.gz")])
    common.atomic_json(REPORT/"audit.json",dict(resamples=REPEATS,seed=SEED,codes=CODES,rows=len(compact),
            files={(f.relative_to(old.ROOT) if f.is_absolute() else f).as_posix():old.digest(f) for f in files}))


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("--preview",action="store_true")
    with threadpool_limits(limits=1):main(cmd.parse_args().preview)
