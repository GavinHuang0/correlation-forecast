"""Build 5G local unlabeled text queues and a common training-overlap exclusion."""
import json
from pathlib import Path
import pandas as pd
from scripts import news5_reference as ref, news5e_prepare as prep
from scripts.forecast_transfer import common

LOCAL=Path("outputs/forecast_transfer/news/forecast")
REPORT=Path("experiments/forecast_transfer/news/forecast")
RAW=LOCAL.parent/"routing"
PROMPTS=LOCAL/"prompts.jsonl"


def overlap(a,source,part):
    dev=part[part.split.eq("development")]
    ids=(set(dev.uid)|set(dev.context_id))-{""}
    known=source[source.uid.isin(ids)]
    if set(known.uid)!=ids or len(dev)!=160:
        raise ValueError("Development corpus mismatch")
    # Prior reports used by reviewers are conservatively withheld too.
    body=known.excerpt.map(ref.canon)
    match=(a.article_id.isin(known.provider_article_id) |
           a.headline.map(ref.canon).isin(known.canon) |
           a.normalized_title_cluster_id.isin(known.normalized_title_cluster_id) |
           a.description.map(ref.canon).isin(body[body.str.len()>=60]))
    return a.loc[match,["extract_id"]].drop_duplicates().reset_index(drop=True)


def main():
    LOCAL.mkdir(exist_ok=True,parents=True)
    REPORT.mkdir(exist_ok=True,parents=True)
    a=pd.read_parquet(RAW/"articles.parquet").query("primary")
    b=pd.read_parquet(RAW/"assignments.parquet").query("visible")
    if len(a)!=17938 or (a.publication>=a.cutoff).any() or a.forecast_date.max()>pd.Timestamp("2026-06-30"):
        raise ValueError("Unknown forecast sample")
    chosen=a[a.primary_first].set_index("extract_id")
    if len(chosen)!=17934 or not chosen.index.is_unique or set(chosen.index)!=set(a.extract_id):
        raise ValueError("Invalid extraction keys")
    part=pd.read_csv(ref.ROOT/"partition.csv",keep_default_na=False)
    src=pd.read_parquet(ref.LOCAL/"source.parquet")
    withheld=overlap(a,src,part)
    common.atomic_parquet(LOCAL/"exclude.parquet",withheld)
    print("Withheld",len(withheld),flush=True)
    links=b.merge(a[["article_id","extract_id"]],on="article_id",how="left",validate="m:1")
    if links.extract_id.isna().any():raise ValueError("Missing source")
    pairs=links[["extract_id","stock"]].drop_duplicates().sort_values(["extract_id","stock"])
    names=prep.cov.d2.load_targets(prep.cov.TARGETS)
    aliases=prep.cov.d2.build_aliases(names,prep.cov.d2.load_static_rules(prep.cov.RULES,names))
    companies={k.ticker:k for k in names}
    items=chosen.rename(columns={"headline":"title","description":"excerpt"}).assign(
        prior_title="",uid=chosen.index).reset_index(drop=True)
    docs=prep.prepare(items,[],aliases)
    for stock,g in pairs.groupby("stock"):
        block=items[items.uid.isin(g.extract_id)]
        extra=prep.prepare(block,[companies[stock]],aliases)
        docs.extend(d for d in extra if d["task"]=="firm")
    if len(docs)!=len(pairs)+len(items) or len({(d["task"],d["key"]) for d in docs})!=len(docs):
        raise ValueError("Missing firm mentions or key collision")
    common.atomic_text(PROMPTS,"".join(json.dumps(d,ensure_ascii=False)+"\n" for d in docs))
    print("Articles",len(items),"firm links",len(pairs),flush=True)


if __name__=="__main__":
    main()
