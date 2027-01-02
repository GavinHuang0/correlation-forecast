"""5I. Check original publisher metadata against a stratified set of 5H excerpts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import time
from urllib.parse import urlsplit
import urllib.error
import urllib.request

import pandas as pd

from scripts import news5_coverage as c, news5h_features as h
from scripts.forecast_transfer import common, csv

ROOT = h.ROOT.parent / "timing"
OUT = h.OUT.parent / "timing"
HOSTS = ("www.fool.com", "www.benzinga.com", "www.globenewswire.com", "www.investing.com")
KEYS = {"datepublished": "published", "datemodified": "modified", "article:published_time": "published",
        "article:modified_time": "modified", "og:updated_time": "modified",
        "datecreated": "created", "article:published": "published"}


def utc(value):
    if not isinstance(value, str) or not re.match(r"^\d{4}-\d\d-\d\d[T ]\d\d:\d\d", value):
        return None
    try:
        stamp = pd.Timestamp(value)
        if stamp.tz is not None and 1990 < stamp.year < 2100:
            return stamp.tz_convert("UTC").isoformat()
    except (ValueError, OverflowError):
        pass
    return None


class Clocks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.values = {}
        self.ld = False

    def note(self, key, value):
        name = KEYS.get(str(key).lower())
        when = utc(value) if name else None
        if when:
            self.values.setdefault(name, set()).add(when)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "script":
            self.ld = "ld+json" in (a.get("type") or "").lower()
        if tag == "meta":
            for key in ["property", "name", "itemprop"]:
                self.note(a.get(key), a.get("content"))

    def handle_endtag(self, tag):
        if tag == "script":
            self.ld = False

    def inspect_ld(self, obj):
        if isinstance(obj, list):
            for element in obj:
                self.inspect_ld(element)
        elif isinstance(obj, dict):
            if "article" in str(obj.get("@type", "")).lower():
                for key, val in obj.items():
                    self.note(key, val)
            if "@graph" in obj:
                self.inspect_ld(obj["@graph"])

    def handle_data(self, data):
        if self.ld:
            try:
                self.inspect_ld(json.loads(data))
            except (json.JSONDecodeError, RecursionError):
                pass


def source():
    path = c.NORMAL
    if common.sha256_file(path) != json.loads((c.ROOT/"audit.json").read_bytes())["files"][path.as_posix()]:
        raise ValueError("Unexpected Massive archive")
    _, a, _, excluded, _ = h.g.load()
    drops = pd.read_parquet(h.g.LOCAL / "filters/duplicate_decisions.parquet")
    a = a[~a.extract_id.isin(excluded) & ~a.extract_id.isin(drops[drops.removed].extract_id)]
    a = a.sort_values(["publication","article_id"]).drop_duplicates("extract_id")
    urls = pd.read_csv(path, usecols=["provider_article_id", "article_url", "publisher_name"])
    d = a.merge(urls, left_on="article_id", right_on="provider_article_id", validate="1:1")
    if len(d) != 17530:
        raise ValueError("Unexpected 5H sample")
    d["host"] = d.article_url.map(lambda u: urlsplit(u).netloc)
    d["half"] = c.period(d.forecast_date)
    d["last_hour"] = d.cutoff - d.publication <= pd.Timedelta("1h")
    return d


def sample(d):
    sub = d.loc[d.host.isin(HOSTS) & d.article_url.str.startswith("https://")].copy()
    sub["rank"] = sub.article_id.map(lambda k: hashlib.sha256(("5I|" + k).encode()).hexdigest())
    rows = sub.sort_values("rank").groupby(["host", "half", "last_hour"]).head(2)
    if len(rows) != 64:
        raise ValueError("Incomplete strata")
    return rows


def allowed(url):
    parsed = urlsplit(url)
    return parsed.scheme == "https" and parsed.netloc in HOSTS


class SameHost(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not allowed(newurl) or urlsplit(newurl).netloc != urlsplit(req.full_url).netloc:
            raise urllib.error.HTTPError(req.full_url, code, "redirect outside source", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(part):
    opener = urllib.request.build_opener(SameHost())
    for row in part.itertuples():
        path = OUT / "pages" / (row.rank + ".json")
        if path.exists():
            continue
        if not allowed(row.article_url):
            raise ValueError("Unexpected publisher")
        meta = dict(article_id=row.article_id, status="error", values={})
        try:
            req = urllib.request.Request(row.article_url, headers={"User-Agent": "HistoricalTimestampResearch/1.0"})
            with opener.open(req, timeout=15) as res:
                data = res.read(2_000_000)
                meta.update(status=str(res.status), page_sha256=hashlib.sha256(data).hexdigest())
                clocks = Clocks()
                clocks.feed(data.decode("utf-8", errors="replace"))
                clocks.close()
                meta["values"] = {k: sorted(v) for k, v in clocks.values.items()}
        except urllib.error.HTTPError as e:
            meta["status"] = str(e.code)
        except (OSError, ValueError) as e:
            meta["status"] = type(e).__name__
        meta["retrieved"] = datetime.now(timezone.utc).isoformat()
        common.atomic_json(path, meta)
        if meta["status"] == "429":
            break
        time.sleep(1.25)


def score(row, meta):
    values = meta["values"]
    def unique(key):
        seq = values.get(key, [])
        return pd.Timestamp(seq[0]) if len(seq) == 1 else pd.NaT
    first, last = unique("published"), unique("modified")
    return dict(sample=row.rank[:12], host=row.host, half=row.half, last_hour=row.last_hour,
                status=meta["status"], feed_utc=row.publication, cutoff_utc=row.cutoff,
                page_utc=first, modified_utc=last, pub_known=pd.notna(first), mod_known=pd.notna(last),
                conflicting=any(len(values.get(k, []))>1 for k in ("published", "modified")),
                within_minute=pd.notna(first) and abs(first-row.publication) < pd.Timedelta("1min"),
                pub_past_cutoff=first >= row.cutoff, mod_past_cutoff=last >= row.cutoff,
                gap_seconds=(first-row.publication).total_seconds())


def main(fetch=False):
    d = source()
    rows = sample(d)
    if fetch:
        with ThreadPoolExecutor(max_workers=len(HOSTS)) as pool:
            list(pool.map(download, [block for _,block in rows.groupby("host")]))
    results, paths = [], []
    for row in rows.itertuples():
        path = OUT / "pages" / (row.rank + ".json")
        if path.exists():
            meta = json.loads(path.read_bytes())
            if meta["article_id"] != row.article_id:
                raise ValueError("Mismatched page")
            paths.append(path)
        else:
            meta = {"status":"not_fetched","values":{}}
        results.append(score(row,meta))
    table = pd.DataFrame(results)
    fields = ["pub_known","mod_known","conflicting","within_minute","pub_past_cutoff","mod_past_cutoff"]
    stats = table.assign(retrieved=table.status.eq("200")).groupby("host")[["retrieved",*fields]].sum()
    stats["sample"] = table.groupby("host").size()
    csv(ROOT/"publishers.csv",stats.reset_index())
    csv(ROOT/"pages.csv",table)
    csv(ROOT/"sources.csv", d.groupby("publisher_name").agg(excerpts=("article_id","size"),
        last_hour=("last_hour","sum")).reset_index())
    paths += [c.NORMAL, h.g.LOCAL/"filters/duplicate_decisions.parquet", Path("scripts/news5i_pages.py")]
    common.atomic_json(ROOT/"pages.json",dict(files={p.as_posix(): common.sha256_file(p) for p in paths}))
    print(stats.to_string())
    print(table.groupby(["host","status"]).size())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    main(ap.parse_args().fetch)
