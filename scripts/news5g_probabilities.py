"""Apply the fixed 5E models to archived inputs. No forecast outcomes."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from scripts import news5e_fit as fit, news5g_vectors as gpu
from scripts.forecast_transfer import common
from scripts.news5g_prepare import LOCAL, RAW, PROMPTS

TASKS={"article":fit.CORE,"firm":("firm",)}
TAGS=("w17","words","emb","qwen","hybrid")


def columns(field):
    return ["p_central"] if field=="firm" else [field+"_"+c for c in fit.CODES[field] if field!="status" or c!="X"]


def validate(p):
    if not np.isfinite(p).all() or (p<0).any():
        raise ValueError("Invalid scores")
    np.testing.assert_allclose(p.sum(1),1,rtol=0,atol=1e-7)


def w17():
    """Check the entire v1 interval against identical W17 model input, including warm-up."""
    a=pd.read_parquet(RAW/"articles.parquet").query("selected")
    with gzip.open(fit.old.CORPUS/"selected_articles.jsonl.gz","rt",encoding="utf8") as f:
        d=fit.old.indexed(r for r in map(json.loads,f) if "2024-07-01"<=r["forecast_date"]<="2026-06-30")
    if set(d)!=set(a.article_id) or not a.extract_id.isin(d).all():
        raise ValueError("W17 coverage")
    for row in a.itertuples():
        if d[row.extract_id]["model_text_sha256"]!=row.text_sha256 or d[row.article_id]["forecast_date"]!=str(row.forecast_date.date()):
            raise ValueError("W17 excerpt or timing mismatch")
    prob=fit.old.read_flan(d)
    result=a[["extract_id"]].drop_duplicates().reset_index(drop=True)
    p=np.stack([prob[k].mean(0) for k in result.extract_id])
    validate(p)
    result[columns("event")]=p
    return result


def vectors(tag,task,keys):
    folder=LOCAL/"vectors"/tag
    meta=json.loads((folder/"meta.json").read_bytes())
    original=json.loads((fit.DEST/tag/"meta.json").read_bytes())
    if (meta["input_hash"]!=gpu.extract.digest(PROMPTS) or meta["runner"]!=gpu.extract.digest(Path(gpu.__file__))
            or meta["code"]!=original["code_hash"] or meta["revision"]!=original["revision"]):
        raise ValueError("Changed 5E inputs or code")
    names,blocks=[],[]
    for name,record in sorted(meta["blocks"].items()):
        if not name.startswith(task+"_"):
            continue
        path=folder/(name+".npz")
        if gpu.extract.digest(path)!=record["sha256"]:
            raise ValueError("Changed vector file")
        with np.load(path,allow_pickle=False) as src:
            names.extend(src["keys"])
            blocks.append(src["x"])
    pos=pd.Index(names).get_indexer(keys)
    if len(names)!=len(keys) or (pos<0).any() or len(set(pos))!=len(keys):
        raise ValueError("Incomplete "+tag+" "+task)
    return np.vstack(blocks)[pos]


def classify(task,docs,dev,tag,base,checks):
    """Use only the 5E development fold to estimate the unscaled classifiers."""
    keys=docs.key
    tr=np.flatnonzero(dev.split.eq("development"))
    later=np.flatnonzero(dev.split.eq("evaluation"))
    if task=="article":
        result=pd.DataFrame({"extract_id":keys})
    else:
        result=keys.str.rsplit("_",n=1,expand=True)
        result.columns=["extract_id","stock"]
    if tag=="words":
        vocab=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True).fit(dev.text.iloc[tr])
        x=vocab.transform(pd.concat([dev.text,docs.text],ignore_index=True))
    else:
        raw=vectors(tag,task,keys)
        x=fit.features(np.vstack([base[tag][task],raw]),tr)
    # Replay the earlier experiment before projecting the classifier into the archive.
    te=np.r_[later,np.arange(len(dev),len(dev)+len(docs))]
    for field in TASKS[task]:
        k=len(fit.CODES[field])
        y=np.array([fit.CODES[field].index(v) for v in dev[field]])
        p=fit.fit(x,y,tr,te,k)
        validate(p)
        ref=checks[(checks.model==tag)&(checks.field==field)].set_index("key")
        prev=ref.loc[dev.key.iloc[later],["raw"+str(i) for i in range(k)]]
        np.testing.assert_allclose(p[:len(later)],prev.to_numpy(),rtol=0,atol=1e-8)
        out=p[len(later):]
        if field=="firm":out=out[:,1:]
        if field=="status":
            np.testing.assert_array_equal(out[:,3],0)
            out=out[:,:3]
        result[columns(field)]=out
    return result


def blend(a,b,task):
    """A is the 4B model, B the 0.6B encoder. Keep 4B event probabilities."""
    keys=["extract_id"]+(["stock"] if task=="firm" else [])
    pd.testing.assert_frame_equal(a[keys],b[keys])
    out=a.copy()
    for field in TASKS[task]:
        if field!="event":
            c=columns(field)
            out[c]=(a[c]+b[c])/2
    return out


def save(d,tag,task):
    keys=["extract_id"]+(["stock"] if task=="firm" else [])
    if d.duplicated(keys).any() or d.isna().any().any():
        raise ValueError("Invalid outputs")
    common.atomic_parquet(LOCAL/f"{tag}_{task}.parquet",d)
    print(tag,task,len(d),flush=True)


def main(tags):
    if "w17" in tags:save(w17(),"w17","article")
    rows=fit.check_inputs()
    checks=pd.read_parquet(fit.DEST/"scores.parquet").query("scheme=='primary'")
    docs=pd.DataFrame(map(json.loads,PROMPTS.read_text(encoding="utf8").splitlines()))
    cache,_,_=fit.load_vectors(rows,[tag for tag in ("emb","qwen") if tag in tags])
    for task in TASKS:
        data=docs[docs.task==task].reset_index(drop=True)
        for tag in ("words","emb","qwen"):
            if tag in tags:
                save(classify(task,data,rows[task],tag,cache,checks),tag,task)
        if "hybrid" in tags:
            a,b=(pd.read_parquet(LOCAL/f"{m}_{task}.parquet") for m in ("qwen","emb"))
            save(blend(a,b,task),"hybrid",task)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("tags",nargs="*",default=TAGS)
    args=parser.parse_args()
    if set(args.tags)-set(TAGS):raise ValueError("Unknown model")
    with threadpool_limits(limits=1):main(args.tags)
