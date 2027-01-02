"""5B. Matched local extractor screening. The scorer never reads price or forecast outcomes."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler,normalize
from threadpoolctl import threadpool_limits
from scripts import forecast_qwen_benchmark as prior
from scripts.news5_extract import OUT,BENCH,TASKS,FIELDS,GROUPS,rows
from scripts.forecast_transfer import csv,common

ROOT=Path("experiments/forecast_transfer/news")
REPORT=ROOT/"benchmark"
EXTRACT=OUT/"extract"
G="group"
S="shock_scope"
E="event_family"
D="directional_alignment"
I="information_status"
LABELS={k:list(v) for k,v in TASKS.items()}
MAP=np.array([prior.GROUP_OF[k] for k in LABELS[E]]+[-1])
ALLOWED=np.array([[1,1,1,0,0],[0,1,1,1,0],[0,1,1,1,0],[0,0,0,0,1]],bool)
REPEATS=2000
SEED=5102


def as_codes(labels,field):
    order={label:i for i,label in enumerate(LABELS[field])}
    return np.array([order.get(item,-1) for item in labels])


def read_scores(file,ids):
    table={f:{} for f in TASKS}
    for row in prior.read(file):
        f,k=row["field"],row["article_id"]
        z=np.array(row["scores"])
        if (f not in TASKS or k in table[f] or row["labels"]!=LABELS[f]
                or z.shape!=(2,len(TASKS[f])) or not np.isfinite(z).all() or (z<0).any()
                or not np.allclose(z.sum(1),1) or max(row["tokens"])>1024):
            raise ValueError("Invalid model score")
        table[f][k]=z
    if any(set(ids)!=set(v) for v in table.values()): raise ValueError("Incomplete article predictions")
    return {f:np.stack([v[k] for k in ids]) for f,v in table.items()}


def vector_file(file,ids):
    with np.load(file,allow_pickle=False) as data:
        keys=data["keys"].tolist()
        x=data["x"]
    if len(set(keys))!=len(keys) or set(ids)!=set(keys) or len(x)!=len(ids) or not np.isfinite(x).all():
        raise ValueError("Vector key mismatch")
    return x[pd.Index(keys).get_indexer(ids)]


def constrained(probs):
    """Maximum probability pair among the schema's legal scope and direction combinations."""
    joint=probs[S][:,:,None]*probs[D][:,None,:]
    encoded=np.where(ALLOWED,joint,-1).reshape(len(joint),-1).argmax(1)
    return np.unravel_index(encoded,ALLOWED.shape)


def design(scores):
    return np.column_stack([np.log(np.clip(scores[f],1e-8,1)).mean(axis=1) for f in TASKS])


def features(x,tr,embedding):
    if embedding:
        # Center using development rows. Give each unit vector the norm of a standardized score row.
        return normalize(x-x[tr].mean(axis=0))*np.sqrt(sum(map(len,TASKS.values())))
    return StandardScaler().fit(x[tr]).transform(x)


def logistic(x,tr,te,y,with_joint=False):
    result,prob={},{}
    for f in FIELDS:
        clf=LogisticRegression(C=1.,max_iter=1000,class_weight="balanced").fit(x[tr],y[f][tr])
        result[f]=clf.predict(x[te])
        if with_joint and f in (S,D):
            prob[f]=np.zeros((len(te),len(FIELDS[f])))
            prob[f][:,clf.classes_]=clf.predict_proba(x[te])
    if with_joint:
        a,b=constrained(prob)
        return result,{**result,S:a,D:b}
    return result


def partition(meta,scheme):
    tr=np.flatnonzero(meta[scheme].eq("development"))
    te=np.flatnonzero(meta[scheme].eq("evaluation"))
    expected=(72,228) if scheme=="split" else (52,72)
    if (len(tr),len(te))!=expected or set(tr)&set(te): raise ValueError("Unexpected article split")
    if not (meta.iloc[tr].split.eq("development").all() and meta.iloc[te].split.eq("evaluation").all()):
        raise ValueError("Mixed labels")
    if scheme=="chronological" and meta.iloc[tr].date.max()>=meta.iloc[te].date.min():
        raise ValueError("Temporal overlap")
    return tr,te


def setup(tags,small):
    bench=prior.indexed(rows("benchmark"))
    ids=list(bench)
    labels=prior.indexed(prior.read(prior.SILVER))
    split=ROOT/"labels/splits.csv"
    meta=pd.read_csv(split).set_index("article_id").loc[ids]
    files=[BENCH,prior.SILVER,split,ROOT/"PLAN.md",REPORT/"weights.json",prior.SCHEMA]
    if len(set(ids))!=300 or set(ids)!=set(labels) or len(meta)!=300:
        raise ValueError("Key mismatch")
    def check(table):
        if set(table)!=set(ids) or any(table[k]["target_ticker"]!=bench[k]["target"]["ticker"] for k in ids):
            raise ValueError("Assigned firm changed")
    check(labels)
    for k in ids:
        if (labels[k]["benchmark_split"]!=bench[k]["benchmark_split"] or meta.loc[k,"split"]!=bench[k]["benchmark_split"]
                or meta.loc[k,"date"]!=bench[k]["time_published_utc"][:10]):
            raise ValueError("Label or date mismatch")
    def assigned(table):
        return {f:as_codes([table[k]["labels"][f] for k in ids],f) for f in FIELDS}
    y=assigned(labels)
    if any((z<0).any() for z in y.values()) or not ALLOWED[y[S],y[D]].all(): raise ValueError("Bad reference")
    incumbents={}
    for name in prior.INCUMBENTS:
        path=prior.SAVED/name/"massive_description.jsonl"
        files.append(path)
        table=prior.indexed(prior.read(path))
        check(table)
        incumbents[name]=assigned(table)
    scores,embeddings={},{}
    cached=prior.OUT/"benchmark_qwen.jsonl"
    files.append(cached)
    scores["qwen_original"]=read_scores(cached,ids)
    for tag in tags:
        loc=EXTRACT/tag
        info=json.loads((loc/"info.json").read_bytes())
        if info["input_hash"]!=prior.digest(BENCH): raise ValueError("Article input changed")
        files.append(loc/"info.json")
        if tag!="emb":
            for style,run in info["runs"].items():
                file=loc/(style+".jsonl")
                if prior.digest(file)!=run["sha256"]: raise ValueError("Changed predictions")
                scores[tag+"_"+style]=read_scores(file,ids)
                files.append(file)
        f=loc/"features.npz"
        embeddings[tag+"_probe"]=vector_file(f,ids)
        files.append(f)
    docs=[bench[k]["headline"]+" "+bench[k]["article_text"] for k in ids]
    return meta,y,incumbents,scores,embeddings,docs,bench,files


def classify(meta,scheme,y,base,scores,vectors,docs):
    tr,te=partition(meta,scheme)
    truth={f:a[te] for f,a in y.items()}
    pred={m:{f:z[te] for f,z in fields.items()} for m,fields in base.items()}
    bow=TfidfVectorizer(sublinear_tf=True).fit([docs[i] for i in tr]).transform(docs)
    def learned(name,x):
        pred[name],pred[name+"_joint"]=logistic(x,tr,te,y,with_joint=True)
    learned("tfidf",bow)
    for k,x in vectors.items():
        learned(k,features(x,tr,True))
    for name,full in scores.items():
        p={f:full[f][te].mean(1) for f in FIELDS}
        pred[name]={f:z.argmax(1) for f,z in p.items()}
        pred[name+"_joint"]=pred[name].copy()
        a,b=constrained(p)
        pred[name+"_joint"].update({S:a,D:b})
        learned(name+"_readout",features(design(full),tr,False))
    return meta.iloc[te],truth,pred,te


def resample(days,n=REPEATS):
    """Resample UTC publication dates. Keep all articles on a drawn date together."""
    ix,unique=pd.factorize(days)
    if min(ix)<0: raise ValueError("Missing dates")
    k=len(unique)
    counts=np.random.default_rng(SEED).multinomial(k,np.full(k,1/k),n)
    return np.vstack([np.ones(len(ix)),counts[:,ix]])


def agreement(y,p,k,w):
    if len(y)!=len(p) or (y<0).any() or (y>=k).any(): raise ValueError("Check labels")
    actual=(y[:,None]==np.arange(k)).astype(float)
    predicted=(p[:,None]==np.arange(k)).astype(float)
    support=w@actual
    tp=w@(actual*predicted)
    f1=2*tp/np.maximum(1.,support+w@predicted)
    return (f1*(support>0)).sum(axis=1)/(support>0).sum(axis=1),(w@(p==y))/w.sum(1)


def binary(a,b):
    tp=(a&b).sum()
    return dict(positive=int(a.sum()),calls=int(b.sum()),tp=int(tp),
                precision=tp/max(1,b.sum()),recall=tp/max(1,a.sum()),f1=2*tp/max(1,a.sum()+b.sum()))


def summarize(meta,y,preds,sample,collect,full=True):
    w=resample(meta.date,REPEATS if full else 0)
    scores={}
    for model,fields in preds.items():
        values=[agreement(y[f],fields[f],len(FIELDS[f]),w) for f in FIELDS]
        values.append(np.mean(values,axis=0))
        scores[model]=values[-1][0]
        good=(fields[S]>=0)&(fields[D]>=0)
        impossible=(good&~ALLOWED[fields[S],fields[D]]).sum()
        for f,(f1,acc) in zip([*FIELDS,"mean"],values):
            collect["general"].append(dict(sample=sample,model=model,field=f,n=len(meta),
                dates=meta.date.nunique(),macro_f1=f1[0],accuracy=acc[0],violations=int(impossible)))
        for key,test in [("common",lambda z:z[S]==1),("macro",lambda z:z[E]==5),
                         ("confirmed_macro_common",lambda z:(z[E]==5)&(z[S]==1)&(z[I]==0))]:
            collect["signals"].append(dict(sample=sample,model=model,signal=key,**binary(test(y),test(fields))))
    if full:
        for model,v in scores.items():
            for baseline in [*prior.INCUMBENTS,"qwen_original_readout","qwen_compact","tfidf"]:
                if model==baseline: continue
                diff=v-scores[baseline]
                lo,hi=np.quantile(diff[1:],[.025,.975])
                collect["paired"].append(dict(sample=sample,model=model,reference=baseline,
                                             difference=diff[0],lo=lo,hi=hi))


def temp_weights(prob,t):
    x=np.log(prob.clip(1e-9,1))/t
    exp=np.exp(x-x.max(1,keepdims=True))
    return exp/exp.sum(axis=1,keepdims=True)


def calibrated(train,y):
    return min([.5,1.,2.,4.,8.],key=lambda t:-np.log(temp_weights(train,t)[np.arange(len(y)),y]).mean())


def match_groups(meta,bench,y,scores,pred,ev,collect,files):
    articles=prior.indexed(rows("forecast"))
    old=prior.read_flan(articles)
    files.extend([prior.CORPUS/"predictions.jsonl",prior.CORPUS/"selected_articles.jsonl.gz"])
    by_text={}
    for key,a in articles.items():
        by_text.setdefault((a["headline"],a["description"] or ""),[]).append(key)
    keys=[by_text.get((b["headline"],b["article_text"][:512]),[]) for b in bench.values()]
    found=np.array([len(z)==1 for z in keys])
    a,b=partition(meta,"split")
    tr=a[found[a]]
    te=b[found[b]]
    if (len(tr),len(te))!=(50,158) or not np.array_equal(b,ev): raise ValueError("Different W17 sample")
    reference=MAP[y[E][te]]
    w=resample(meta.iloc[te].date)
    flan=np.zeros((len(meta),2,4))
    for i in np.flatnonzero(found): flan[i]=old[keys[i][0]]
    cases={"flan_w17":flan,**{m:d[G] for m,d in scores.items()}}
    f1s={}
    summary=[]
    for name,probs in cases.items():
        train=probs[tr].mean(1)
        p=probs[te].mean(1)
        z=p.argmax(1)
        temperature=calibrated(train,MAP[y[E][tr]])
        def brier(x):
            return np.square(x-np.eye(4)[reference]).sum(1)
        raw=brier(p)
        f1,acc=agreement(reference,z,4,w)
        f1s[name]=f1
        if name=="flan_w17": control=raw
        change=(w@(raw-control))/w.sum(1)
        summary.append(dict(model=name,mode="direct",f1=f1[0],accuracy=acc[0],brier=raw.mean(),
                 brier_change=change[0],brier_lo=np.quantile(change[1:],.025),brier_hi=np.quantile(change[1:],.975),
                 development_temperature=temperature,scaled_brier=brier(temp_weights(p,temperature)).mean(),
                 order_agreement=(probs[te,0].argmax(1)==probs[te,1].argmax(1)).mean(),
                 macro_hits=int(((z==2)&(reference==2)).sum()),policy_hits=int(((z==1)&(reference==1)).sum())))
    for name,v in pred.items():
        if name.endswith("_joint"): continue
        key=name+"_mapped"
        z=MAP[v[E][found[b]]]
        f1,acc=agreement(reference,z,4,w)
        f1s[key]=f1
        summary.append(dict(model=key,mode="from_seven",f1=f1[0],accuracy=acc[0],
                      macro_hits=int(((z==2)&(reference==2)).sum()),policy_hits=int(((z==1)&(reference==1)).sum())))
    for stat in summary:
        diff=f1s[stat["model"]]-f1s["flan_w17"]
        lo,hi=np.quantile(diff[1:],[.025,.975])
        collect["groups"].append(dict(**stat,n=len(te),dates=meta.iloc[te].date.nunique(),vs_w17=diff[0],lo=lo,hi=hi))


def main(tags,preview=False):
    from collections import defaultdict
    collect=defaultdict(list)
    meta,y,base,scores,vectors,docs,bench,files=setup(tags,preview)
    ledgers=[]
    for scheme in ["split","chronological"]:
        data,truth,pred,te=classify(meta,scheme,y,base,scores,vectors,docs)
        summarize(data,truth,pred,scheme,collect)
        for m,v in pred.items():
            ledgers.append(pd.DataFrame(dict(article_id=data.index,scheme=scheme,model=m,**v)))
        if scheme=="chronological": continue
        for name,sc in scores.items():
            for f in FIELDS:
                a,b=sc[f][te].argmax(2).T
                collect["order"].append(dict(model=name,field=f,agreement=(a==b).mean()))
        for name,mask in {"unflagged":~data.abstained,"independent_text":~data.spans_splits,
                "visible":data.target_visible|data.peer_visible,"indirect":~(data.target_visible|data.peer_visible),
                "motley":data.publisher.eq("The Motley Fool"),"benzinga":data.publisher.eq("Benzinga")}.items():
            idx=np.flatnonzero(mask)
            summarize(data.iloc[idx],{f:v[idx] for f,v in truth.items()},
                {m:{f:v[idx] for f,v in d.items()} for m,d in pred.items()},name,collect,False)
        match_groups(meta,bench,y,scores,pred,te,collect,files)
    results=pd.DataFrame(collect["general"])
    main=results[results["sample"].eq("split")&results.field.eq("mean")]
    print(main.sort_values("macro_f1",ascending=False)[["model","macro_f1","accuracy","violations"]].round(4).to_string(index=False))
    before=prior.REPORT/"followup.csv"
    old=pd.read_csv(before)
    for oldname,new in [("qwen","qwen_original"),("qwen_logistic","qwen_original_readout"),
                         ("tfidf_logistic","tfidf"),("flan_t5_xl","flan_t5_xl"),("llama_3_1","llama_3_1")]:
        a=old[old.model.eq(oldname)&~old.field.eq("group")].set_index("field")
        b=results[results.model.eq(new)&results["sample"].eq("split")].set_index("field")
        np.testing.assert_allclose(a.macro_f1,b.loc[a.index].macro_f1,atol=1e-8,rtol=0)
    files.append(before)
    dest=OUT/"preview" if preview else REPORT
    for name,rows_ in collect.items():
        path=dest/(name+".csv")
        csv(path,rows_)
        files.append(path)
    path=dest/"predictions.csv"
    csv(path,pd.concat(ledgers,ignore_index=True))
    files.append(path)
    common.atomic_json(dest/"audit.json",dict(tags=tags,repeats=REPEATS,seed=SEED,labels=LABELS,
                 files={p.relative_to(prior.ROOT).as_posix() if p.is_absolute() else p.as_posix():common.sha256_file(p)
                        for p in files}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--preview",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        main(["qwen"] if args.preview else ["qwen","olmo","emb"],args.preview)
