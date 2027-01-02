"""5B. Audit article splits, visible evidence and label provenance without exporting provider text."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from scripts import build_v2_deterministic_news_features as d2
from scripts.forecast_transfer import csv,common

ROOT=Path("experiments/forecast_transfer/news/labels")
BENCH=Path("data/benchmarks/news_text_ablation_300/v1")
REF=Path("annotations/news_provider_fulltext/v1_0")
SILVER=REF/"gpt_5_6_sol_silver.jsonl"
ALPHA=Path("annotations/chatgpt_5_6_sol_reference_coarse_v0_2.jsonl")
OLDER=Path("outputs/flan_t5/shared/benchmark_300/annotation_batches/all_inputs.jsonl")
SCHEMA=Path("config/news_feature_schema_coarse.json")
FIELDS=json.loads(SCHEMA.read_bytes())["closed_label_fields"]
SPLIT="2026-06-01"
ALIGNMENT={
    "common":{"common_direction_unclear","same_direction","opposite_direction"},
    "mixed":{"common_direction_unclear","same_direction","opposite_direction"},
    "idiosyncratic":{"single_firm_only","same_direction","opposite_direction"},
    "unclear":{"unclear"},
}


def records(*paths):
    return [json.loads(row) for p in paths for row in p.read_text("utf8").splitlines()]


def unique(rows):
    indexed={r["article_id"]:r for r in rows}
    if len(rows)!=len(indexed): raise ValueError("Repeated article ID")
    return indexed


def cluster(titles,docs,dates):
    """Label-blind lexical overlap heuristic, using only material available to description models."""
    def cosine(texts):
        x=TfidfVectorizer(ngram_range=(1,2),stop_words="english",sublinear_tf=True).fit_transform(texts)
        return (x@x.T).toarray()
    title,text=map(cosine,(titles,docs))
    days=pd.DatetimeIndex(dates).to_numpy(dtype="datetime64[D]").astype(int)
    week=np.abs(days[:,None]-days[None,:])<=7
    linked=(title>=.70)|(text>=.65)|(week&((title>=.35)|(text>=.20)))
    _,groups=connected_components(linked,directed=False)
    return groups


def evidence_stats(quote,short,reference,digest):
    """Compute exact matches and a rough fraction of shared non-stopword tokens."""
    def terms(text):
        return set(re.findall(r"\b\w+\b",text.lower()))-ENGLISH_STOP_WORDS
    if (hashlib.sha256(quote.encode()).hexdigest() if quote else None)!=digest:
        raise ValueError("Evidence digest mismatch")
    if quote and quote not in reference: raise ValueError("Untraceable quote")
    words=terms(quote)
    return dict(evidence_chars=len(quote),exact=bool(quote and quote in short),
                token_recall=len(words&terms(short))/len(words) if words else np.nan)


def assemble(massive,silver,parts,full):
    if any(set(massive)!=set(d) for d in [silver,parts,full]): raise ValueError("ID mismatch")
    targets=d2.load_targets(d2.DEFAULT_UNIVERSE)
    aliases=d2.build_aliases(targets,d2.load_static_rules(d2.DEFAULT_RULES,targets))
    def detect(text):
        return d2.detected_entities(text,set(),targets,aliases)
    details,checks,titles,shorts=[],[],[],[]
    for key,m in massive.items():
        s,raw,doc=silver[key],parts[key],full[key]
        ticker=m["target"]["ticker"]
        if (s["benchmark_split"]!=m["benchmark_split"] or s["target_ticker"]!=ticker
                or m["target"]!=doc["target"] or s["labels"]!=raw["labels"]
                or s["abstained"]!=bool(raw["abstain_reason"]) or m["headline"]!=doc["headline"]):
            raise ValueError("Inconsistent source documents")
        if s["labels"]["directional_alignment"] not in ALIGNMENT[s["labels"]["shock_scope"]]:
            raise ValueError("Invalid scope-to-direction hierarchy")
        title=m["headline"]
        short=title+"\n\n"+m["article_text"]
        reference=title+"\n\n"+doc["full_text"]
        titles.append(title)
        shorts.append(short)
        observed=detect(short)
        bounded=detect(title+"\n\n"+m["article_text"][:512]) if len(m["article_text"])>512 else observed
        tagged=set(m["vendor_tickers"])
        peers=set(m["target"]["known_sector_peers"])
        details.append(dict(article_id=key,split=s["benchmark_split"],publisher=m["source"],
                            date=m["time_published_utc"][:10],ticker=ticker,sector=m["target"]["sector"],
                            description_chars=len(m["article_text"]),fulltext_chars=len(doc["full_text"]),
                            target_visible=ticker in observed,target_in_body=ticker in detect(doc["full_text"]),
                            target_bounded=ticker in bounded,
                            target_tagged=ticker in tagged,peer_visible=bool(peers&observed),
                            peer_tagged=bool(peers&tagged),abstained=s["abstained"]))
        for f,labels in FIELDS.items():
            label=s["labels"][f]
            quote=raw["evidence"][f]
            if (label not in labels or bool(quote)!=s["evidence_present"][f]
                    or s["evidence_grounded"][f]!=(True if quote else None)):
                raise ValueError("Unknown label or missing evidence")
            checks.append(dict(article_id=key,field=f,label=label,
                      **evidence_stats(quote,short,reference,s["evidence_sha256"][f])))
    data=pd.DataFrame(details)
    data["cluster"]=cluster(titles,shorts,data.date)
    data["spans_splits"]=data.groupby("cluster").split.transform("nunique").gt(1)
    data["shared_day"]=data.groupby("date").split.transform("nunique").gt(1)
    data["chronological"]=np.select(
        [data.split.eq("development")&data.date.lt(SPLIT),data.split.eq("evaluation")&data.date.ge(SPLIT)],
        ["development","evaluation"],default="exclude")
    if data.split.value_counts().to_dict()!={"evaluation":228,"development":72}:
        raise ValueError("Wrong panel")
    if data.date.min()<"2026-03-01" or data.date.max()>"2026-07-25" or not data.groupby("ticker").size().eq(10).all():
        raise ValueError("Unexpected benchmark range")
    checks=pd.DataFrame(checks)
    evidence=checks.assign(present=checks.evidence_chars.gt(0)).groupby("article_id")[["present","exact"]].sum()
    data=data.join(evidence.add_prefix("evidence_"),on="article_id")
    duplicate_counts=dict(duplicate_titles=len(data)-len(set(titles)),
                          duplicate_title_descriptions=len(data)-len(set(shorts)),
                          duplicate_full_bodies=len(data)-len({row["full_text"] for row in full.values()}))
    return data,checks,duplicate_counts


def summarize(data,checks):
    joined=checks.merge(data,on="article_id",validate="m:1")
    evidence,support,scope=[],[],[]
    for split in ["development","evaluation","all"]:
        p=data if split=="all" else data[data.split.eq(split)]
        for field,labels in FIELDS.items():
            mask=(joined.field==field)&joined.article_id.isin(p.article_id)
            sel=joined[mask]
            e=sel[sel.evidence_chars.gt(0)]
            evidence.append(dict(split=split,field=field,rows=len(sel),with_quote=len(e),exact=int(e.exact.sum()),
                           median_chars=e.evidence_chars.median(),mean_token_recall=e.token_recall.mean(),
                           recall_defined=e.token_recall.count(),zero_token_recall=e.token_recall.eq(0).sum()))
            for label in labels:
                c=sel[sel.label.eq(label)]
                support.append(dict(split=split,field=field,label=label,rows=len(c),unflagged=(~c.abstained).sum(),
                    visible_target=c.target_visible.sum(),benzinga=c.publisher.eq("Benzinga").sum(),
                    fool=c.publisher.eq("The Motley Fool").sum(),
                    chronological=c.chronological.ne("exclude").sum()))
        for publisher in ["all",*sorted(p.publisher.unique())]:
            c=p if publisher=="all" else p[p.publisher.eq(publisher)]
            scope.append(dict(split=split,publisher=publisher,rows=len(c),dates=c.date.nunique(),first=c.date.min(),
                    last=c.date.max(),shared_day=c.shared_day.sum(),shared_cluster=c.spans_splits.sum(),
                    clusters=c.cluster.nunique(),abstained=c.abstained.sum(),target_visible=c.target_visible.sum(),
                    target_in_body=c.target_in_body.sum(),target_tagged=c.target_tagged.sum(),
                    target_bounded=c.target_bounded.sum(),
                    target_or_peer_visible=(c.target_visible|c.peer_visible).sum(),
                    target_or_peer_tagged=(c.target_tagged|c.peer_tagged).sum(),
                    median_description_chars=c.description_chars.median(),median_fulltext_chars=c.fulltext_chars.median(),
                    over_512=c.description_chars.gt(512).sum()))
    return {"evidence":evidence,"support":support,"coverage":scope}


def features(row,arm):
    """Metadata before any headline processing. Do not use dates as a proxy for events."""
    d={}
    if arm in ("publisher","combined"):
        d["source"]=row["source"]
    if arm in ("tags","combined"):
        tags=set(row["vendor_tickers"])
        target=row["target"]
        peers=set(target["known_sector_peers"])
        d.update(target=target["ticker"],sector=target["sector"],
                 tagged=int(target["ticker"] in tags),peers=len(peers&tags),
                 total=np.log1p(len(tags)))
        d.update({"tag_"+symbol:1. for symbol in sorted(tags)})
    return d


def shortcuts(data,inputs,silver):
    scores=[]
    predictions=[]
    for method in ("split","chronological"):
        dev=data.loc[data[method]=="development","article_id"].tolist()
        test=data.loc[data[method]=="evaluation","article_id"].tolist()
        if not test or not dev or set(dev)&set(test):
            raise ValueError("Invalid benchmark split")
        if method=="chronological" and max(inputs[k]["time_published_utc"] for k in dev)>=min(
                inputs[k]["time_published_utc"] for k in test):
            raise ValueError("Mixed date ranges")
        for arm in ("majority","publisher","tags","combined"):
            if arm!="majority":
                vec=DictVectorizer()
                x=vec.fit_transform([features(inputs[k],arm) for k in dev])
                y=vec.transform([features(inputs[k],arm) for k in test])
            def target(keys,f):
                return np.array([silver[k]["labels"][f] for k in keys])
            pred=pd.DataFrame(dict(article_id=test,partition=method,model=arm))
            vals=[]
            for f,labels in FIELDS.items():
                train=target(dev,f)
                if arm=="majority":
                    pred[f]=max(labels,key=lambda code:(train==code).sum())
                else:
                    model=LogisticRegression(C=1,class_weight="balanced",max_iter=1000)
                    pred[f]=model.fit(x,train).predict(y)
                actual=target(test,f)
                result=f1_score(actual,pred[f],labels=np.unique(actual),average="macro",zero_division=0)
                accuracy=float((actual==pred[f]).mean())
                vals.append((result,accuracy))
                scores.append(dict(partition=method,model=arm,field=f,development=len(dev),evaluation=len(test),
                                  macro_f1=result,accuracy=accuracy))
            mean_f1,mean_accuracy=np.mean(vals,axis=0)
            scores.append(dict(partition=method,model=arm,field="mean",development=len(dev),evaluation=len(test),
                               macro_f1=mean_f1,accuracy=mean_accuracy))
            predictions.append(pred)
    return {"shortcuts":scores,"shortcut_predictions":pd.concat(predictions,ignore_index=True)}


def main():
    batch_files=sorted((BENCH/"gpt_batches").glob("batch_*.jsonl"))
    label_files=sorted((REF/"parts").glob("batch_*.jsonl"))
    desc=BENCH/"massive_description.jsonl"
    silver=unique(records(SILVER))
    inputs=unique(records(desc))
    data,checks,diagnostics=assemble(inputs,silver,unique(records(*label_files)),
                                    unique(records(*batch_files)))
    outputs=[ROOT/"splits.csv"]
    csv(outputs[0],data)
    tables=summarize(data,checks)
    tables.update(shortcuts(data,inputs,silver))
    for name,table in tables.items():
        path=ROOT/f"{name}.csv"
        csv(path,table)
        outputs.append(path)
    older=unique(records(OLDER))
    older_labels=unique(records(ALPHA))
    if older.keys()!=older_labels.keys() or set(older)&set(silver): raise ValueError("Prior label ID mismatch")
    time=[x["time_published_utc"][:10] for x in older.values()]
    evals=data[data.split.eq("evaluation")]
    dev=data[data.split.eq("development")]
    table=checks.pivot(index="article_id",columns="field",values="label").loc[evals.article_id]
    macro=table[table.event_family.eq("macro_market")]
    selection=json.loads((BENCH/"manifest.json").read_bytes())["selection"]
    paths=[desc,SILVER,SCHEMA,ALPHA,OLDER,BENCH/"manifest.json",BENCH/"alpha_summary.jsonl",
           REF/"gpt_5_6_sol_silver.manifest.json",Path("config/news_target_universe_30.json"),
           Path("config/news_deterministic_v2_static_rules.json"),*batch_files,*label_files,*outputs]
    details=dict(**diagnostics,clusters=data.cluster.nunique(),largest_cluster=int(data.groupby("cluster").size().max()),
          shared_clusters=data.loc[data.spans_splits,"cluster"].nunique(),
          eval_after_all_dev=int(evals.date.gt(dev.date.max()).sum()),
          chronological_split=data.chronological.value_counts().to_dict(),
          macro_eval_scope=macro.shock_scope.value_counts().to_dict(),
          macro_eval_status=macro.information_status.value_counts().to_dict(),
          common_confirmed_macro_eval=int((macro.shock_scope.eq("common")&macro.information_status.eq("confirmed")).sum()),
          selection_eligibility=selection["eligibility_counts"],
          july_evaluation_publishers=evals.loc[evals.date.ge("2026-07-01"),"publisher"].value_counts().to_dict(),
          chronological_publishers={k:v.publisher.value_counts().to_dict() for k,v in
              data[data.chronological.ne("exclude")].groupby("chronological")},
          alpha_matches=len(records(BENCH/"alpha_summary.jsonl")),
          older_alpha=dict(rows=len(older),first=min(time),last=max(time),publishers=len({x["source"] for x in older.values()})),
          files={p.as_posix():common.sha256_file(p) for p in paths})
    common.atomic_json(ROOT/"audit.json",details)
    print({k:v for k,v in details.items() if k!="files"})


if __name__=="__main__":
    main()
