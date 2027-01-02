"""Post-screen comparison of W17 and probes on identical, bounded event-group inputs."""
import argparse
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from scripts.news5_score import (prior,REPORT,ROOT,OUT,EXTRACT,MAP,E,G,agreement,resample,partition,
                               read_scores,vector_file,features,as_codes,csv,calibrated,temp_weights,common)


def read_data(tags):
    bench=prior.indexed(prior.rows("benchmark"))
    articles=prior.indexed(prior.rows("forecast"))
    flan=prior.read_flan(articles)
    meta=pd.read_csv(ROOT/"labels/splits.csv").set_index("article_id").loc[list(bench)].copy()
    silver=prior.indexed(prior.read(prior.SILVER))
    y=MAP[as_codes([silver[i]["labels"][E] for i in meta.index],E)]
    ids={}
    for key,item in articles.items():
        ids.setdefault((item["headline"],item["description"] or ""),[]).append(key)
    flan_scores=np.full((len(meta),2,4),np.nan)
    docs=[]
    for i,(key,item) in enumerate(bench.items()):
        pair=(item["headline"],item["article_text"][:512])
        docs.append(" ".join(pair))
        keys=ids.get(pair,[])
        if len(keys)==1: flan_scores[i]=flan[keys[0]]
    found=np.isfinite(flan_scores).all(axis=(1,2))
    if found.sum()!=208: raise ValueError("Wrong sample")
    names={"flan_w17":flan_scores}
    vectors={}
    for tag in tags:
        path=EXTRACT/tag
        if tag!="emb": names[tag]=read_scores(path/"compact.jsonl",meta.index)[G]
        vectors[tag]=vector_file(path/"features.npz",meta.index)
    return meta,y,docs,names,vectors,found


def probe(x,train,test,y):
    model=LogisticRegression(class_weight="balanced",C=1.,max_iter=1000)
    model.fit(x[train],y[train])
    prob=np.zeros((len(test),4))
    prob[:,model.classes_]=model.predict_proba(x[test])
    return prob


def test_models(y,docs,names,vectors,train,test):
    yield "flan_w17",names["flan_w17"][test].mean(axis=1)
    for tag,scores in names.items():
        avg=scores.mean(axis=1)
        temp=calibrated(avg[train],y[train])
        yield tag+"_temp",temp_weights(avg[test],temp)
        if tag=="flan_w17": continue
        yield tag+"_direct",avg[test]
        logs=np.log(scores.clip(1e-8,1)).mean(axis=1)
        yield tag+"_scores",probe(features(logs,train,False),train,test,y)
    for tag,v in vectors.items():
        yield tag+"_hidden",probe(features(v,train,True),train,test,y)
    x=TfidfVectorizer(sublinear_tf=True).fit([docs[i] for i in train]).transform(docs)
    yield "tfidf",probe(x,train,test,y)


def contrast(reference,v):
    diff=v-reference
    lo,hi=np.quantile(diff[1:],[.025,.975])
    return float(diff[0]),lo,hi


def run(tags,preview):
    meta,y,docs,names,vectors,found=read_data(tags)
    results,byclass,lists=[],[],[]
    for scheme in ("split","chronological"):
        a,b=partition(meta,scheme)
        train,test=a[found[a]],b[found[b]]
        if scheme=="split" and (len(train),len(test))!=(50,158): raise ValueError("Incorrect W17 coverage")
        w=resample(meta.date.iloc[test])
        actual=y[test]
        for name,p in test_models(y,docs,names,vectors,train,test):
            if not np.isfinite(p).all() or not np.allclose(p.sum(1),1): raise ValueError("Invalid prediction")
            pred=p.argmax(1)
            f,acc=agreement(actual,pred,4,w)
            brier=(w@np.square(p-np.eye(4)[actual]).sum(1))/w.sum(1)
            if name=="flan_w17": ref,base=f,brier
            delta,lo,hi=contrast(ref,f)
            change,low,high=contrast(base,brier)
            results.append(dict(sample=scheme,train=len(train),test=len(test),dates=meta.date.iloc[test].nunique(),
                model=name,macro_f1=f[0],accuracy=acc[0],delta=delta,lo=lo,hi=hi,brier=brier[0],
                brier_change=change,brier_lo=low,brier_hi=high))
            lists.append(pd.DataFrame(p,columns=list(prior.GROUPS)).assign(sample=scheme,model=name,
                                     article_id=meta.index[test],actual=actual))
            for c,label in enumerate(prior.GROUPS):
                tp=int(((actual==c)&(pred==c)).sum())
                n=int((actual==c).sum())
                calls=int((pred==c).sum())
                byclass.append(dict(sample=scheme,model=name,label=label,support=n,calls=calls,correct=tp,
                                    precision=tp/max(1,calls),recall=tp/max(1,n),f1=2*tp/max(1,n+calls)))
    dest=OUT/"preview" if preview else REPORT
    csv(dest/"bounded.csv",results)
    csv(dest/"bounded_classes.csv",byclass)
    # Rounding a near tie to ten decimals can change the predicted class.
    common.atomic_text(dest/"bounded_probabilities.csv",pd.concat(lists,ignore_index=True).to_csv(
        index=False,lineterminator="\n",float_format="%.17g"))
    print(pd.DataFrame(results)[["sample","model","train","test","macro_f1","delta","lo","hi","brier"]].round(3).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--preview",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(["qwen"] if args.preview else ["qwen","olmo","emb"],args.preview)
