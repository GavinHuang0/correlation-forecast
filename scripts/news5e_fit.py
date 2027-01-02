"""5E chronological classifiers. No links to forecast errors, prices, or earlier classifier fits."""
import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize,StandardScaler
from threadpoolctl import threadpool_limits

from scripts import news5e_infer as infer, forecast_qwen_benchmark as old
from scripts.news5e_prepare import ROOT,DEST,REPORT,INPUT
from scripts.forecast_transfer import common,csv

# X has no status or novelty examples. No conflict model is fit.
CODES=dict(event="OPMX",scope="FSMX",status="FAOX",novelty="NURCX",review="01",surprise="01",
           firm="01",relation="DUR")
CORE=("event","scope","status")
DEV="development"
EVAL="evaluation"
MODELS=("prior","words","emb","flan","olmo","qwen","mean")
DIRECT=("event","firm","relation")
GROUP="component"
SCALE=np.sqrt(24.)
GRID=(.5,.67,.8,1.,1.25,1.5,2.,3.)


def check_inputs():
    files={}
    for source in (ROOT/"sample.json",ROOT/"audit.json"):
        for file,h in json.loads(source.read_bytes())["files"].items():
            if old.digest(Path(file))!=h: raise ValueError("Changed input "+file)
            files[file]=h
    frame=pd.read_parquet(INPUT)
    meta=pd.read_csv(ROOT/"labels.csv",keep_default_na=False)
    part=pd.read_csv(ROOT/"partition.csv",keep_default_na=False)
    pd.testing.assert_frame_equal(meta[part.columns],part)
    if not frame.uid.equals(meta.uid) or not frame.published.equals(meta.published):
        raise ValueError("Input and label order")
    meta["day"]=pd.to_datetime(meta.published,utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    if any(meta.day[meta.split.eq(DEV)]>="2026-04-01") or any(meta.day[meta.split.eq(EVAL)]<"2026-04-12"):
        raise ValueError("Temporal overlap")
    if any(set(meta.loc[meta[field]&meta.split.eq(DEV),GROUP]) & set(meta.loc[meta[field]&meta.split.eq(EVAL),GROUP])
           for field in ("primary","strict")):raise ValueError("Related holdout rows")
    if meta[meta.primary].groupby("split").size().to_dict()!={DEV:160,EVAL:133}:
        raise ValueError("Primary partition changed")
    if set(meta.status)-set("FAO") or set(meta.novelty)-set("NURC"):
        raise ValueError("Review new labels")
    meta["review"]=meta.review_flag.astype(int).astype(str)
    meta["surprise"]=meta.surprise.ne("X").astype(int).astype(str)
    meta["relation"]=meta.novelty.where(meta.novelty.isin(["U","R"]),"D")
    frame=frame.merge(meta.drop(columns=["published"]),on="uid",validate="1:1")
    prompts=pd.DataFrame(map(json.loads,infer.PROMPTS.read_text(encoding="utf8").splitlines()))
    if prompts.duplicated(["task","key"]).any(): raise ValueError("Ambiguous key")
    rows={}
    for task,g in prompts.groupby("task"):
        current=g.assign(uid=g.key.str[:16]).merge(frame,on="uid",validate="m:1")
        if task=="firm":
            current["ticker"]=current.key.str[17:]
            current["firm"]=[str(int(k in f.split("+"))) for k,f in zip(current.ticker,current.firms)]
            current["candidate_count"]=current.groupby("uid").uid.transform("size")
            if int(current.firm.astype(int).sum())!=sum(len(x.split("+")) for x in meta.firms if x!="-"):
                raise ValueError("Lost a positive firm")
        rows[task]=current
    if set(rows["pair"].uid)!=set(meta.loc[meta.context_id.ne(""),"uid"]): raise ValueError("Context mismatch")
    if len(rows["article"])!=320: raise ValueError("Missing article")
    return rows


def load_vectors(rows,tags):
    features,raw,info={}, {}, []
    for tag in tags:
        folder=DEST/tag
        meta=json.loads((folder/"meta.json").read_bytes())
        if meta["input_hash"]!=old.digest(infer.PROMPTS) or meta["code_hash"]!=old.digest(Path(infer.__file__)):
            raise ValueError("Input or extraction version mismatch "+tag)
        features[tag],raw[tag]={},{}
        for field,d in rows.items():
            path=folder/f"{field}.npz"
            record=meta["fields"][field]
            if old.digest(path)!=record["sha256"]: raise ValueError("Representation changed")
            with np.load(path,allow_pickle=False) as obj:
                lookup=pd.Index(obj["keys"])
                pos=lookup.get_indexer(d.key)
                if (pos<0).any() or len(lookup)!=len(pos) or len(set(pos))!=len(pos):
                    raise ValueError("Keys differ")
                x=obj["x"][pos].astype(np.float64)
                if not np.isfinite(x).all(): raise ValueError("Invalid hidden state")
                features[tag][field]=x
                consistency=None
                if tag!="emb":
                    p=obj["direct"][pos].astype(float)
                    np.testing.assert_allclose(p.sum(2),1,atol=2e-7)
                    consistency=float((p[:,0].argmax(1)==p[:,1].argmax(1)).mean())
                    raw[tag][field]=p.mean(1)/p.mean(1).sum(1,keepdims=True)
            info.append(dict(tag=tag,task=field,revision=meta["revision"],load_verify_seconds=meta["load_verify_seconds"],
                             peak_mib=meta["peak_mib"],dim=x.shape[1],order_agreement=consistency,**record))
    return features,raw,info


def splits(m,scheme):
    """Purge earlier members of any component reused in a monthly calibration block."""
    train=(m.split.eq(DEV)&m[scheme])
    test=m.split.eq(EVAL) & (True if scheme=="primary" else m.strict)
    result=[]
    for start,end in [("2026-02-01","2026-03-01"),("2026-03-01","2026-04-01")]:
        val=train&m.day.ge(start)&m.day.lt(end)
        earlier=train&m.day.lt(start)&~m[GROUP].isin(m.loc[val,GROUP])
        if not val.any() or not earlier.any():raise ValueError("Missing training block")
        result.append((np.flatnonzero(earlier),np.flatnonzero(val)))
    result.append((np.flatnonzero(train),np.flatnonzero(test)))
    for i,(tr,te) in enumerate(result):
        if m.day.iloc[tr].max()>=m.day.iloc[te].min() or set(m.uid.iloc[tr])&set(m.uid.iloc[te]):
            raise ValueError("Bad chronology")
        scored=te if i<2 else te[m.iloc[te][scheme].to_numpy()]
        if set(m[GROUP].iloc[tr])&set(m[GROUP].iloc[scored]): raise ValueError("Related scoring inputs")
    return result


def scaled(p,temp):
    # Powers keep structurally excluded options at zero.
    a=np.power(p,1/temp)
    return a/a.sum(axis=1,keepdims=True)


def temperature(y,p):
    """Use Brier error in earlier rolling predictions, breaking ties toward one."""
    def key(t):
        return (np.square(scaled(p,t)-np.eye(p.shape[1])[y]).sum(1).mean(),abs(np.log(t)))
    return min(GRID,key=key)


def restrict(field,p,m):
    out=p.copy()
    if field=="novelty":
        out[np.ix_(m.context_id.eq("").to_numpy(),[1,2])]=0
        if (out.sum(1)==0).any(): raise ValueError("No available class")
    return out/out.sum(1,keepdims=True)


def features(x,tr):
    return normalize(x-x[tr].mean(0))*SCALE


def fit(x,y,tr,te,k):
    if len(np.unique(y[tr]))==1:
        return np.eye(k)[np.repeat(y[tr[0]],len(te))]
    c=LogisticRegression(C=1.,max_iter=1000,class_weight="balanced").fit(x[tr],y[tr])
    result=np.zeros((len(te),k))
    result[:,c.classes_]=c.predict_proba(x[te])
    return result


def designs(task,frame,tr,rows,cache):
    d=frame
    docs=d.text.copy()
    if task=="novelty":
        other=rows["pair"].set_index("uid").text
        docs=d.uid.map(other).fillna(d.text)
    word=TfidfVectorizer(sublinear_tf=True,ngram_range=(1,2)).fit(docs.iloc[tr])
    x=word.transform(docs)
    yield "words",x
    extra=None
    if task=="firm":
        extra=np.column_stack([d.headline.astype(float),d.position.astype(float),np.log1p(d.mentions.astype(float)),d.candidate_count])
    if task in {"relation","novelty"}:
        gap=(pd.to_datetime(d.published,utc=True)-pd.to_datetime(d.prior_published_at_utc.replace("",pd.NA),utc=True)).dt.total_seconds()
        extra=np.column_stack([d.context_id.ne("").astype(float),d.similarity,np.log1p(gap.fillna(0)/3600)])
    if extra is not None:
        extra=StandardScaler().fit(extra[tr]).transform(extra)
        yield "structure",extra
        yield "words_structure",hstack([x,extra],format="csr")
    for model,rep in cache.items():
        key={"firm":"firm","relation":"pair"}.get(task,"article")
        vec=features(rep[key],tr)
        if task=="novelty":
            # Center pair representations only on paired development cases.
            loc=rows["pair"].set_index("uid").index.get_indexer(d.uid)
            selected=loc[tr][loc[tr]>=0]
            pairs=features(rep["pair"],selected)
            padded=np.zeros_like(vec)
            padded[loc>=0]=pairs[loc[loc>=0]]
            vec=np.hstack([vec,padded])/np.sqrt(2)
        yield model,vec
        if extra is not None: yield model+"_structure",np.hstack([vec,extra])


def oneblock(task,m,tr,te,rows,cache,direct):
    targets=CORE+("review","surprise") if task=="article" else (task,)
    labels={f:np.array([CODES[f].index(z) for z in m[f]]) for f in targets}
    result={f:{} for f in targets}
    for f,y in labels.items():
        freq=np.bincount(y[tr],minlength=len(CODES[f]))
        result[f]["prior"]=np.tile(freq/len(tr),(len(te),1))
    for name,x in designs(task,m,tr,rows,cache):
        for f,y in labels.items():
            result[f][name]=fit(x,y,tr,te,len(CODES[f]))
    for f,r in result.items():
        if "qwen" in r:
            r["mean"]=(r["qwen"]+r["emb"])/2
            if "structure" in r:
                r["mean_structure"]=(r["qwen_structure"]+r["emb_structure"])/2
        if f in DIRECT:
            key={"firm":"firm","relation":"pair","event":"article"}[f]
            for name,v in direct.items():
                if name=="emb": continue
                r[name+"_direct"]=v[key][te]
                r[name+"_mix"]=(v[key][te]+r[name])/2
        if f=="firm":
            r["all_mentions"]=np.tile([0.,1.],(len(te),1))
            r["headline"]=np.eye(2)[m.headline.iloc[te].astype(int)]
        for name in r:
            r[name]=restrict(f,r[name],m.iloc[te])
    return result,labels


def ledger(m,scheme,task,rows,cache,direct):
    rolling=defaultdict(list)
    parts=splits(m,scheme)
    for i,(tr,te) in enumerate(parts):
        candidates,labels=oneblock(task,m,tr,te,rows,cache,direct)
        if i<2:
            for f,r in candidates.items():
                for name,p in r.items(): rolling[f,name].append((labels[f][te],p))
    collected=[]
    for f,r in candidates.items():
        for name,p in r.items():
            y0,p0=map(np.concatenate,zip(*rolling[f,name]))
            t=temperature(y0,p0)
            q=scaled(p,t)
            out=m.iloc[te][["uid","key","component","publisher","stratum","day","primary","strict","context_id"]].copy()
            out=out.assign(scheme=scheme,field=f,model=name,actual=labels[f][te],
                           train=len(tr),calibration=len(y0),temperature=t)
            for j in range(p.shape[1]):
                out[f"raw{j}"]=p[:,j]
                out[f"p{j}"]=q[:,j]
            collected.append(out)
    return pd.concat(collected,ignore_index=True)


def legacy(m):
    """Reference W17 only when both the headline and bounded excerpt are identical."""
    articles=old.indexed(old.rows("forecast"))
    probs=old.read_flan(articles)
    by_text=defaultdict(list)
    for key,row in articles.items():
        by_text[row["headline"],row["description"] or ""].append(key)
    rows=[]
    for row in m[m.primary & m.split.eq(EVAL)].itertuples():
        keys=by_text.get((row.title,row.excerpt),[])
        if len(keys)==1:
            pr=probs[keys[0]].mean(0)
            rows.append(dict(uid=row.uid,actual=CODES["event"].index(row.event),
                             **{f"p{i}":p for i,p in enumerate(pr)}))
    return pd.DataFrame(rows)


def main(tags):
    rows=check_inputs()
    cache,raw,stats=load_vectors(rows,tags)
    report=REPORT if len(tags)==len(infer.TAGS) else DEST/"preview"
    report.mkdir(exist_ok=True,parents=True)
    folds=[]
    output=[]
    for scheme in ("primary","strict"):
        for task in ("article","firm","relation","novelty"):
            m=rows[dict(novelty="article",relation="pair").get(task,task)]
            for j,(a,b) in enumerate(splits(m,scheme)):
                scored=b if j<2 else b[m.iloc[b][scheme].to_numpy()]
                folds.append(dict(scheme=scheme,task=task,fold=j,train=len(a),train_last=m.day.iloc[a].max(),
                                  predictions=len(b),scored=len(scored),test_first=m.day.iloc[scored].min(),
                                  test_last=m.day.iloc[scored].max(),sensitivity_only=len(b)-len(scored),
                                  shared_components=len(set(m[GROUP].iloc[a])&set(m[GROUP].iloc[scored]))))
            output.append(ledger(m,scheme,task,rows,cache,raw))
            print(scheme,task,len(output[-1]),flush=True)
    table=pd.concat(output,ignore_index=True)
    csv(report/"folds.csv",folds)
    csv(report/"runtime.csv",stats)
    csv(report/"legacy.csv",legacy(rows["article"]))
    path=DEST/("scores.parquet" if report==REPORT else "preview.parquet")
    common.atomic_parquet(path,table)
    print("Saved",len(table),path)


if __name__=="__main__":
    command=argparse.ArgumentParser()
    command.add_argument("tags",nargs="*",default=list(infer.TAGS))
    with threadpool_limits(limits=1):
        main(command.parse_args().tags)
