"""5D. Freeze an excerpt-only reference sample and prior-story context, without outcomes."""
from pathlib import Path
from hashlib import sha256
import json
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

from scripts import news5_coverage as cov, news5_events as events, jump_news, forecast_qwen_benchmark as prior
from scripts.forecast_transfer import common, csv

ROOT=Path("experiments/forecast_transfer/news/reference")
LOCAL=Path("outputs/forecast_transfer/news/reference")
KEY="provider_article_id"
START="2026-01-12"
PERIODS={"development":(START,"2026-04-01"),"evaluation":("2026-04-12","2026-07-27")}
# Uniform sample first. Remainder is an enriched challenge set.
COUNTS={"uniform":60,"issuer":30,"spy":10,"broad":12,"expectations":16,"wire":12,"related":20}
SEED="5D-reference-1"


def digest(s):
    return sha256(s.encode("utf8")).hexdigest()


def canon(text):
    return " ".join(re.findall(r"\w+",text.casefold()))


def context(d):
    """Nearest earlier excerpt in a trailing seven-day window. Same timestamps excluded."""
    vector=HashingVectorizer(n_features=2**19,ngram_range=(1,2),stop_words="english",
                             alternate_sign=False,norm="l2",dtype=np.float64)
    x=vector.transform(d.title+" "+d.title+" "+d.excerpt)
    idx=pd.DatetimeIndex(d.utc)
    if not idx.is_monotonic_increasing: raise ValueError("Unsorted timestamps")
    left=idx.searchsorted(idx-pd.Timedelta(days=7))
    right=idx.searchsorted(idx)
    top=np.full(len(d),-1)
    strength=np.zeros(len(d))
    for j in range(0,len(d),256):
        stop=min(j+256,len(d))
        if right[stop-1]<=left[j]: continue
        sim=(x[j:stop]@x[left[j]:right[stop-1]].T).toarray()
        for i in range(j,stop):
            if left[i]==right[i]: continue
            scores=sim[i-j,left[i]-left[j]:right[i]-left[j]]
            k=scores.argmax()
            strength[i]=scores[k]
            if scores[k]>=.15: top[i]=int(left[i]+k)
    return top,strength


def source():
    cols=[KEY,"published_at_utc","title","description","publisher_name","query_tickers","url_sha256",
          "normalized_title_cluster_id"]
    d=pd.read_csv(cov.NORMAL,usecols=cols,keep_default_na=False)
    if d[KEY].duplicated().any(): raise ValueError("Duplicate input")
    d["utc"]=pd.to_datetime(d.published_at_utc,utc=True)
    d["date"]=d.utc.dt.tz_convert(cov.ZONE).dt.strftime("%Y-%m-%d")
    old=list(prior.rows("benchmark"))
    covered={canon(x["headline"]) for x in old}
    existing=set(zip(d.title,d.published_at_utc))
    if not all((q["headline"],q["time_published_utc"]) in existing for q in old):
        raise ValueError("Missing 5B records")
    d=d[d.date.between("2026-01-04","2026-07-26")].sort_values(["utc",KEY]).reset_index(drop=True)
    d["excerpt"]=d.description.str[:512]
    d["canon"]=d.title.map(canon)
    d["body"]=d.excerpt.map(canon)
    d["uid"]=d[KEY].str[:16]
    if d.uid.duplicated().any(): raise ValueError("Ambiguous shortened key")
    old5a=set(pd.read_csv(events.DEST/"release_articles.csv").article_id)
    old5a.update(pd.read_csv(events.DEST/"trace.csv")[KEY])
    d["prior_review"]=d.canon.isin(covered)|d[KEY].isin(old5a)
    # Prior context is retrieved from the original stream, without the previous reference judgments.
    d["previous"],d["similarity"]=context(d)
    d["broad"]=events.broad(d.title)
    d["expectations"]=(d.title+" "+d.excerpt).str.contains(jump_news.SURPRISE)
    d["rank"]=d[KEY].map(lambda v:digest(SEED+v))
    return d


def choose(d,targets,aliases):
    result=[]
    claimed=set()
    for split,(start,end) in PERIODS.items():
        q=d[(d.date>=start)&(d.date<end)&~d.prior_review].sort_values("rank")
        def identities(i):
            r=d.loc[i]
            return {("id",r.uid),("title",r.canon),("cluster",r.normalized_title_cluster_id),
                    ("url",r.url_sha256)}|({("body",r.body)} if len(r.body)>=60 else set())
        def take(kind,rows,n,stock=""):
            count=0
            for i in rows:
                if stock and not cov.has_name(d.at[i,"title"]+"\n"+d.at[i,"excerpt"],stock,aliases):
                    continue
                keys=identities(i)
                if not claimed.isdisjoint(keys): continue
                r=d.loc[i]
                claimed.update(keys)
                prev=int(r.previous)
                result.append(dict(uid=r.uid,split=split,stratum=kind,assigned_stock=stock,
                       published=r.published_at_utc,publisher=r.publisher_name,
                       context_id=d.at[prev,"uid"] if prev>=0 else "",similarity=float(r.similarity),
                       text_hash=digest(r.title+"\n"+r.excerpt)))
                count+=1
                if count==n: return
            raise ValueError((split,kind,stock,count,n))
        take("uniform",q.index,COUNTS["uniform"])
        for t in sorted(targets,key=lambda t:t.ticker):
            take("issuer",q.index,1,t.ticker)
        take("spy",q.index[q.query_tickers.eq("SPY")],COUNTS["spy"])
        take("broad",q.index[q.broad],COUNTS["broad"])
        take("expectations",q.index[q.expectations],COUNTS["expectations"])
        take("wire",q.index[q.publisher_name.eq("GlobeNewswire Inc.")],COUNTS["wire"])
        take("related",q.sort_values(["similarity","rank"],ascending=[False,True]).index,COUNTS["related"])
    return pd.DataFrame(result)


def split_reviews(a):
    """One main pass plus a stratified quarter read by both reviewers, shuffled separately."""
    a=a.copy()
    a["draw"]=a.uid.map(lambda s:digest("replicate"+s))
    a["replicate"]=False
    for _,g in a.groupby(["split","stratum"]):
        n={"uniform":15,"issuer":8,"spy":2,"broad":3,"expectations":4,"wire":3,"related":5}[g.stratum.iloc[0]]
        a.loc[g.sort_values("draw").index[:n],"replicate"]=True
    for name in ("a","b"):
        # Interleave both time periods and all strata within each pass.
        mask=a.replicate.copy()
        for _,g in a[~a.replicate].groupby(["split","stratum"]):
            ids=g.sort_values("draw").index
            mask.loc[ids[::2] if name=="a" else ids[1::2]]=True
        v=a[mask].uid.map(lambda s:digest(name+s)).sort_values()
        a[name]=""
        a.loc[v.index,name]=[f"{name}{j:03d}" for j in range(1,len(v)+1)]
    return a.drop(columns="draw").sort_values(["published","uid"]).reset_index(drop=True)


def export(a,d):
    path=ROOT/"manifest.csv"
    if path.exists():
        recorded=pd.read_csv(path,keep_default_na=False)
        pd.testing.assert_frame_equal(recorded,a,check_dtype=False,atol=1e-10,rtol=0)
    lookup=d.set_index("uid")
    for who in ["a","b"]:
        lines=[]
        for row in a[a[who]!=""].sort_values(who).to_dict("records"):
            v=lookup.loc[row["uid"]]
            prev=row["context_id"]
            line=f'{row[who]} {v.published_at_utc[:16]} | {v.title} | {v.excerpt}'
            if prev:
                u=lookup.loc[prev]
                line+=f' | EARLIER {u.published_at_utc[:16]} {u.title} | {u.excerpt}'
            lines.append(" ".join(line.split()))
        common.atomic_text(LOCAL/f"{who}.txt","\n".join(lines)+"\n")
    details=d[d.uid.isin(set(a.uid)|set(a.context_id))].copy()
    common.atomic_parquet(LOCAL/"source.parquet",details)
    # Give future extractors the same evidence without tags, strata or decisions.
    packet=a[["uid","published"]].copy()
    for name in ("title","excerpt"):
        packet[name]=a.uid.map(lookup[name])
    for name in ("published_at_utc","title","excerpt"):
        packet["prior_"+name]=a.context_id.map(lookup[name]).fillna("")
    common.atomic_parquet(LOCAL/"inputs.parquet",packet)
    csv(path,a)


def main():
    d=source()
    tar=cov.d2.load_targets(cov.TARGETS)
    aliases=cov.d2.build_aliases(tar,cov.d2.load_static_rules(cov.RULES,tar))
    a=split_reviews(choose(d,tar,aliases))
    if len(a)!=320 or a.uid.duplicated().any() or a.replicate.sum()!=80:
        raise ValueError("Sample changed")
    print(pd.crosstab(a.stratum,a.split))
    print(pd.crosstab(a.publisher,a.split))
    print(a[["a","b"]].ne("").sum())
    print(a.groupby(["split","stratum"]).similarity.min())
    export(a,d)
    files=[cov.NORMAL,prior.BENCH.relative_to(prior.ROOT),cov.RULES,cov.TARGETS,events.DEST/"release_articles.csv",
           events.DEST/"trace.csv",ROOT/"manifest.csv",LOCAL/"a.txt",LOCAL/"b.txt",LOCAL/"inputs.parquet"]
    common.atomic_json(ROOT/"sample.json",dict(seed=SEED,periods=PERIODS,counts=COUNTS,
         files={p.as_posix():prior.digest(p) for p in files}))


if __name__=="__main__":
    main()
