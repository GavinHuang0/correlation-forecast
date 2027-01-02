"""Historical third-party news observation checks. Never use today's page as an earlier version."""
import argparse
from contextlib import closing
import hashlib
import sqlite3
from pathlib import Path
import urllib.request

import pandas as pd

from scripts import news5_coverage as cov, selection_benchmark as frozen
from scripts.forecast_transfer import common, csv

REPORT = Path("experiments/forecast_transfer/news/timing/vendors")
CACHE = Path("outputs/forecast_transfer/news/timing/vendors")
ROUTE = CACHE.parents[1] / "routing/articles.parquet"
FOLDER = CACHE.parents[1] / "forecast"
EXCLUDE = FOLDER / "exclude.parquet"
SCREEN = FOLDER / "filters/duplicate_decisions.parquet"
# Dated from the public FinDB commit log, in UTC. The files are verified before SQLite opens them.
PINS = {
    "5566b76472532bb85b2665ff16fe821f2b319640": (
        "2026-03-31T10:51:32Z", "218a417dcb06aafddc8d3a17907892784d2ea804e8d61fa7098c7adefef48450"),
    "488187e2d505ee1acfcbc033ff52493760966855": (
        "2026-04-21T11:03:54Z", "f55b88156c2596957685af3b64db22712de2c9d657ac0578d8be9ffef5dd8952"),
    "830d6957f3efce93794ebbacc0248288549e119e": (
        "2026-06-30T12:07:48Z", "d6235121bff823def67b21c92ed9f6824552e0f7422f4ab9655a887bae6e2307"),
}


def snapshot(sha, fetch):
    when, digest = PINS[sha]
    path = CACHE / (sha + ".db")
    if fetch and not path.exists():
        url = f"https://raw.githubusercontent.com/MeridianAlgo/FinDB/{sha}/financial_news.db"
        with urllib.request.urlopen(url, timeout=120) as response:
            raw = response.read(100_000_001)
        if len(raw) > 100_000_000 or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Failed to verify downloaded database")
        path.write_bytes(raw)
    if common.sha256_file(path) != digest:
        raise ValueError("Changed archive")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("pragma trusted_schema=OFF")
        db.execute("pragma query_only=ON")
        d = pd.read_sql_query(
            "select title, content, summary, source, url, published_date, scraped_date from financial_news", db)
    d["commit"] = pd.Timestamp(when)
    d["captured"] = pd.to_datetime(d.scraped_date, utc=True, errors="raise")
    d["reported"] = pd.to_datetime(d.published_date, utc=True, errors="raise", format="mixed")
    if d.url.duplicated().any() or d[["url","captured","reported","title"]].isna().any().any():
        raise ValueError("Missing or repeated snapshot identity")
    if d.captured.gt(d.commit).any():
        raise ValueError("Collection timestamp exceeds commit")
    d["body"] = d.content.fillna("").str.len().gt(100)
    d["signature"] = [hashlib.sha256("\0".join(parts).encode()).hexdigest()
                      for parts in d[["title","summary","content"]].fillna("").itertuples(index=False, name=None)]
    return d.drop(columns=["content", "summary", "published_date", "scraped_date"])


def combine(frames):
    """Retain the earliest sampled text per URL, audit changes independently of article labels."""
    raw = pd.concat(frames, ignore_index=True).sort_values("commit", kind="stable")
    raw["repeated"] = raw.url.duplicated()
    raw["new_text"] = raw.repeated & ~raw.duplicated(["url", "signature"])
    raw["new_capture"] = raw.repeated & ~raw.duplicated(["url", "captured"])
    summary = raw.groupby("commit", as_index=False).agg(
        rows=("url","size"), first_insert=("captured","min"), last_insert=("captured","max"),
        repeated_urls=("repeated","sum"), different_text=("new_text","sum"),
        different_insertion_time=("new_capture","sum"))
    return raw[~raw.repeated].copy(), summary


def identify(d, sessions):
    """Only match explicit names in the archived headline. Do not rely on vendor labels."""
    targets = cov.d2.load_targets(cov.TARGETS)
    aliases = cov.d2.build_aliases(targets, cov.d2.load_static_rules(cov.RULES, targets))
    d["day"] = cov.dates_for(d.captured, sessions)
    d["commit_day"] = cov.dates_for(d.commit, sessions)
    d["matches"] = [[s for s in aliases if cov.has_name(t, s, aliases)] for t in d.title]
    d["named"] = d.matches.str.len().gt(0)
    if d.day.isna().any() or d.commit_day.lt(d.day).any():
        raise ValueError("Invalid morning")
    return d


def overlaps(d):
    a = pd.read_parquet(ROUTE, columns=["article_id","primary","extract_id","forecast_date","cutoff"])
    a = a[a.primary]
    skip = pd.read_parquet(EXCLUDE).extract_id
    screen = pd.read_parquet(SCREEN)
    a = a[~a.extract_id.isin(skip) & ~a.extract_id.isin(screen.loc[screen.removed, "extract_id"])]
    if a.extract_id.nunique() != 17530:
        raise ValueError("5H screen changed")
    columns = ["provider_article_id","article_url","title"]
    raw = pd.read_csv(cov.NORMAL, usecols=columns, keep_default_na=False)
    a = a.merge(raw, left_on="article_id", right_on="provider_article_id", how="left", validate="1:1")
    if a.title.isna().any():
        raise ValueError("Missing Massive story")
    a = a[a.forecast_date.ge(d.day.min())]
    pieces = []
    for field, label, func in [("article_url","url",cov.ov.normalize_url),
                               ("title","title",cov.ov.normalize_title)]:
        seen = d.assign(key=d[label].map(func))
        first = seen[seen.key.ne("")].groupby("key").agg(
            captured=("captured","min"), commit=("commit","min"))
        z = a.assign(key=a[field].map(func)).join(first, on="key")
        pieces.append(dict(match=label, excerpts=z.extract_id.nunique(),
                           ever=z[z.captured.notna()].extract_id.nunique(),
                           inserted_before_cutoff=z[z.captured < z.cutoff].extract_id.nunique(),
                           committed_before_cutoff=z[z.commit < z.cutoff].extract_id.nunique()))
    return pieces


def main(fetch=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    d, versions = combine([snapshot(sha, fetch) for sha in PINS])
    days = pd.DatetimeIndex(frozen.load("t1_etf").forecast_date.drop_duplicates()).sort_values()
    d = identify(d, days)
    d["same_second"] = d.reported.dt.floor("s").eq(d.captured)
    d["within_second"] = d.reported.sub(d.captured).abs().lt(pd.Timedelta(seconds=1))
    stats = d.groupby("source",as_index=False).agg(
        urls=("url","size"), insertion_seconds=("captured","nunique"), dates=("day","nunique"),
        same_second=("same_second","sum"), within_second=("within_second","sum"),
        bodies_over_100_chars=("body","sum"), named_titles=("named","sum"))
    hits = d[d.named].explode("matches")
    stocks = sorted(t.ticker for t in cov.d2.load_targets(cov.TARGETS))
    by_stock = hits.groupby("matches").day.nunique().reindex(stocks, fill_value=0)
    by_stock = by_stock.rename_axis("stock").reset_index(name="mornings")
    session = d.groupby("day").agg(
        urls=("url","size"), insertion_seconds=("captured","nunique"),
        named_titles=("named","sum")
    ).reindex(days[days >= d.day.min()],fill_value=0)
    session["same_session_commit"] = d[d.day == d.commit_day].groupby("day").size().reindex(session.index, fill_value=0)
    session["named_stocks"] = hits.groupby("day").matches.nunique().reindex(session.index,fill_value=0)
    if session.named_stocks.sum() != by_stock.mornings.sum():
        raise ValueError("Coverage mismatch")
    tables = dict(versions=versions, sources=stats, coverage=by_stock,
                  mornings=session.rename_axis("forecast_date").reset_index(), overlap=overlaps(d))
    for label, table in tables.items():
        csv(REPORT/(label + ".csv"), table)
    paths = [ROUTE, EXCLUDE, SCREEN, cov.NORMAL, cov.RULES, cov.TARGETS,
             frozen.MANIFEST, frozen.DATA/"t1_etf.csv", Path("scripts/news5i_vendors.py"),
             *[CACHE/(sha + ".db") for sha in PINS], *REPORT.glob("*.csv")]
    common.atomic_json(REPORT/"audit.json",dict(pins=PINS, unique_urls=len(d),
        insertion_seconds=d.captured.nunique(), urls_on_insertion_morning_commits=int(d.day.eq(d.commit_day).sum()),
        utc_days_with_rows=int(d.captured.dt.normalize().nunique()), sessions_with_rows=d.day.nunique(),
        sessions_with_names=hits.day.nunique(), files={p.as_posix():common.sha256_file(p) for p in paths}))
    print(versions.to_string(index=False), stats.to_string(index=False), session.sum(), tables["overlap"], sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch",action="store_true")
    main(parser.parse_args().fetch)
