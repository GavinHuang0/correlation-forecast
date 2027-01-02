"""Audit Massive response clocks and cross-check publisher dates using public displays."""
import argparse
import gzip
import json
import time

import pandas as pd

from scripts import news5i_snapshots as archive
from scripts.news5i_pages import ROOT, c, common, csv, sample, source


def cache(d):
    """Read only 5H records from the source pages and compare repeated query copies."""
    want = set(d.article_id)
    copies, fields, seen, page_fields = 0, set(), {}, set()
    for group in ["free_v1","free_v1_benchmarks"]:
        base = c.MASSIVE/group
        manifest = json.loads((base/"manifest.json").read_bytes())
        for entry in manifest["pages"]:
            path = base/entry["path"]
            page_fields.update(entry)
            if common.sha256_file(path) != entry["gzip_sha256"]:
                raise ValueError("Changed provider response")
            with gzip.open(path) as file:
                records = json.load(file)["results"]
            for item in records:
                key = item["id"]
                if key in want:
                    fields.update(item)
                    copies += 1
                    view = tuple(item.get(k) for k in ("published_utc","title","description"))
                    if seen.setdefault(key,view) != view:
                        raise ValueError("Unexpected version difference")
    if set(seen) != want:
        raise ValueError("Missing article")
    common.atomic_json(ROOT/"cache.json",dict(excerpts=len(want),query_copies=copies,
                       record_keys=sorted(fields),manifest_page_keys=sorted(page_fields)))


def displayed(rows, pages, extra):
    d = rows.assign(sample=rows["rank"].str[:12]).merge(pages,on="sample",validate="1:1",suffixes=("","_check"))
    d = d.merge(extra, on="sample",how="left",validate="1:1")
    if len(d)!=64 or d.source.notna().sum()!=len(extra):
        raise ValueError("Wrong sample")
    link = d.source.notna()
    if (d.pub_known & link).any() or not d.loc[link,"article_url"].map(archive.base_url).eq(d.loc[link,"source"]).all():
        raise ValueError("Conflicting evidence or link mismatch")
    for key in ("published_et","updated_et"):
        d[key] = pd.to_datetime(d[key]).dt.tz_localize(c.ZONE).dt.tz_convert("UTC")
    d["matched"] = d.within_minute | d.publication.dt.floor("min").eq(d.published_et)
    d["later"] = d.mod_past_cutoff | d.updated_et.ge(d.cutoff)
    d["display"] = link
    return d


def main(online=False):
    d = source()
    pages = pd.read_csv(ROOT/"pages.csv",dtype={"sample":str})
    extra = pd.read_csv(ROOT/"displayed.csv",dtype={"sample":str})
    rows = displayed(sample(d),pages,extra)
    summary = rows.groupby("host").agg(queries=("host","size"),structured=("pub_known","sum"),
            displayed=("display","sum"),matched=("matched","sum"),post_cutoff_update=("later","sum"))
    csv(ROOT/"clocks.csv",summary.reset_index())
    print(summary.to_string())
    text = pd.read_parquet(archive.DATA/"routing/articles.parquet",columns=["article_id","headline","description"])
    evidence = []
    for item in rows[rows.later].merge(text,on="article_id",validate="1:1").itertuples():
        if evidence and online:
            time.sleep(2)
        result = archive.review("wayback",item,online)
        evidence.append(dict(sample=item.sample,url=archive.base_url(item.article_url),**result))
        if result["in_window"]:
            data = archive.check_replay(item,result["earliest"],online)
            evidence[-1].update({"replay_"+k:data[k] for k in ["exact","headline","description","dateModified","datePublished"]})
    csv(ROOT/"updates.csv",evidence)
    cache(d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--online",action="store_true")
    main(ap.parse_args().online)
