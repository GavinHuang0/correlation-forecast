"""Reconstruct market-wide article signals from the complete local Massive query archive."""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from scripts import transfer_calibration as cal
from scripts.forecast_transfer import OUT, ROOT, common, csv

RESULTS = ROOT / "jumps/news"
OUTPUT = OUT / "jumps/news.parquet"
FOLDER = Path("data/features/news_deterministic/massive_v1")
ARTICLES, MANIFEST = FOLDER / "normalized_articles.csv.gz", FOLDER / "manifest.json"
ZONE = "America/New_York"
THEMES = ["macro","trade","stress","surprise","preview","routine",
          "fed","economy","fresh","riskoff","title"]


def rx(phrase):
    return re.compile(r"\b(?:" + phrase + r")\b", re.I)


FED = rx(r"fed(?:eral reserve)?|fomc|powell|central banks?|monetary policy|"
         r"(?:interest )?rate (?:cuts?|hikes?|decisions?)|treasury yields?")
ECONOMY = rx(r"inflation(?:ary)?|consumer prices?|producer prices?|cpi|ppi|pce|"
             r"(?:jobs?|employment|payrolls?) (?:reports?|data|numbers?|growth)|"
             r"nonfarm|non-farm|jobless claims|unemployment|labor market|"
             r"gross domestic product|gdp|retail sales|consumer (?:confidence|sentiment)|"
             r"pmi|recession(?:ary)?|stagflation|economic (?:growth|data|slowdown|indicators?)")
TRADE = rx(r"tariffs?|trade (?:wars?|policy|deals?|tensions?|talks?|disputes?)|"
           r"export (?:curbs?|controls?|restrictions?)|sanctions?|geopolitic(?:al|s)|"
           r"military (?:strikes?|conflicts?)|(?:missile|drone) attacks?|"
           r"(?:israel|iran|ukraine|russia).{0,28}\b(?:war|invasion|conflict|strikes?)|"
           r"(?:war|invasion|conflict|strikes?).{0,28}\b(?:israel|iran|ukraine|russia)")
MARKET = rx(r"s\s*&\s*p(?:\s*500)?|nasdaq(?:\s*100)?|dow jones|dow (?:industrials|futures)|"
            r"wall street|stock (?:market|futures)|broader markets?|(?:global|u\.?s\.?) (?:stocks|markets)|"
            r"equity (?:markets?|futures)|market (?:indexes|indices)|vix|treasury yields?")
STRESS = rx(r"risk[- ]off|sell[- ]?offs?|panic|turmoil|meltdown|volatility|"
            r"turbulence|shock|rout|crash(?:es|ed|ing)?|fear(?:s)?|jitters?|plung(?:e|es|ed|ing)|"
            r"bank(?:ing)? (?:crisis|failure|run)|debt ceiling|government shutdown|contagion")
DOWN = rx(r"risk[- ]off|sell[- ]?offs?|panic|meltdown|rout|crash(?:es|ed|ing)?|"
          r"plung(?:e|es|ed|ing)|tumb(?:le|les|led|ling)|slump(?:s|ed|ing)?|"
          r"plummet(?:s|ed|ing)?|sink(?:s|ing)?|sank|slide[sd]?|slid|sliding|"
          r"fall(?:s|ing)?|fell|drop(?:s|ped|ping)?|declin(?:e|es|ed|ing)|"
          r"bank(?:ing)? (?:crisis|failure|run)|contagion")
SURPRISE = rx(r"unexpected(?:ly)?|surpris(?:e|es|ed|ing|ingly)|"
              r"(?:hotter|cooler|higher|lower|worse|better|stronger|weaker|more|less)"
              r"[- ]than[- ](?:expected|forecast|anticipated)|"
              r"(?:above|below|exceed(?:s|ed)?|miss(?:es|ed)?|beat(?:s)?) (?:the )?(?:consensus|expectations|forecasts)")
PREVIEW = rx(r"preview|ahead of|set to|will (?:announce|release|report)|"
             r"expected to|what to expect|upcoming|due (?:out|today|tomorrow)|"
             r"on tap|eyes? (?:the )?(?:fed|jobs|cpi)|await(?:s|ing)?")
ROUTINE = rx(r"recap|round[- ]?up|what you should know|what to know|"
             r"here(?:'s| is) (?:why|what)|(?:buy|sell|hold) (?:now|today)|"
             r"stocks? to (?:buy|watch)|should you (?:buy|sell)|long[- ]term|dividend stocks?")


def classify(a):
    """No provider scores or price labels. Return nonexclusive lexical indicators."""
    title = a.title.str.replace(r"\s+", " ", regex=True)
    text = title + " . " + a.description.fillna("").str.replace(r"\s+", " ", regex=True)
    out = pd.DataFrame(index=a.index)
    out["fed"] = text.str.contains(FED)
    out["economy"] = text.str.contains(ECONOMY)
    out["macro"] = out.fed | out.economy
    out["trade"] = text.str.contains(TRADE)
    market = text.str.contains(MARKET)
    anchor = market | out.macro | out.trade
    out["stress"] = anchor & text.str.contains(STRESS)
    out["riskoff"] = market & text.str.contains(DOWN)
    out["surprise"] = (out.macro | out.trade) & text.str.contains(SURPRISE)
    out["preview"] = anchor & text.str.contains(PREVIEW)
    out["routine"] = anchor & text.str.contains(ROUTINE)
    out["title"] = (title.str.contains(FED) | title.str.contains(ECONOMY) |
                    title.str.contains(TRADE) | (title.str.contains(MARKET) &
                    (title.str.contains(STRESS) | title.str.contains(DOWN))))
    out["fresh"] = ((out.macro | out.trade | out.stress | out.riskoff) &
                    ~out.preview & ~out.routine & a.afterclose)
    return out[THEMES]


def load():
    meta = common.load_json(MANIFEST)
    complete = meta["collection_completeness"]
    if (not all(complete[k] for k in ["ordinary_ticker_collection_complete",
            "sector_benchmark_collection_complete","control_collection_complete"]) or
            len(complete["complete_query_tickers"]) != 36 or
            meta["generated_files"][ARTICLES.name]["sha256"] != common.sha256_file(ARTICLES) or
            meta["source_files"][str(cal.cal.CAL).replace("/", "\\")] != common.sha256_file(cal.cal.CAL)):
        raise ValueError("Coverage incomplete or archived inputs changed")
    cols = ["provider_article_id","published_at_utc","timestamp_precision","title","description",
            "normalized_title_cluster_id","query_tickers","query_copy_count"]
    a = pd.read_csv(ARTICLES, usecols=cols, keep_default_na=False)
    if (a.provider_article_id.duplicated().any() or a.normalized_title_cluster_id.eq("").any()
            or not a.timestamp_precision.eq("second").all() or len(a) != meta["counts"]["unique_provider_articles"]):
        raise ValueError("Invalid article table")
    a["publication"] = pd.to_datetime(a.published_at_utc,utc=True)
    sessions = cal.cal.sessions()
    schedule = json.loads(cal.cal.CAL.read_bytes())["sessions"]
    closes = pd.DatetimeIndex([s["date"]+" "+s["close"] for s in schedule],tz=ZONE)
    if not closes.tz_localize(None).normalize().equals(sessions):
        raise ValueError("Calendar mismatch")
    return a,sessions,closes


def assign(a, sessions, closes, first):
    """Use the [previous 09:00, current 09:00) interval in New York time."""
    if first < 1 or sessions.has_duplicates or not sessions.is_monotonic_increasing:
        raise ValueError("Expected full trading calendar with preceding session")
    until = (sessions + pd.Timedelta(hours=9)).tz_localize(ZONE).tz_convert("UTC")
    indices = until.searchsorted(a.publication, side="right")
    valid = (indices>=first) & (indices<len(sessions))
    i = indices[valid]
    d = a[valid].copy()
    d["forecast_date"] = sessions[i]
    d["cutoff"] = until[i]
    d["age"] = (d.cutoff-d.publication).dt.total_seconds()/3600
    d["afterclose"] = d.publication.ge(closes[i-1])
    if not (d.age.gt(0) & d.publication.ge(until[i-1])).all():
        raise ValueError("Publication outside window")
    d = d.sort_values(["publication","provider_article_id"]).reset_index(drop=True)
    d["duplicate"] = d.duplicated(["forecast_date","normalized_title_cluster_id"])
    return d


def aggregate(d, dates, minutes):
    """A cutoff change drops late stories, preserving earlier feature values."""
    if minutes not in (0,15) or not d.columns.is_unique:
        raise ValueError("Invalid buffer or duplicate columns")
    p = d[d.age.gt(minutes/60.) & ~d.duplicate].copy()
    p["spy"] = p.query_tickers.str.contains(r"(?:^|;)SPY(?:;|$)")
    p["length"] = p.description.fillna("").str.len()
    g = p.groupby("forecast_date")
    counts = g.size().reindex(dates,fill_value=0)
    out = pd.DataFrame({"n_count":counts,"n_available":counts.gt(0),"n_volume":np.log1p(counts)})
    out["n_spy"] = np.log1p(g.spy.sum().reindex(dates,fill_value=0))
    out["n_afterclose"] = np.log1p(g.afterclose.sum().reindex(dates,fill_value=0))
    out["n_length"] = np.log1p(g.length.mean().reindex(dates,fill_value=0))
    weighted = p[THEMES].mul(np.exp2(-p.age/12),axis=0)
    totals = weighted.groupby(p.forecast_date).sum().reindex(dates,fill_value=0)
    return out.join(np.log1p(totals).add_prefix("n_"))


def main():
    a,sessions,closes = load()
    first = sessions.get_loc(pd.Timestamp("2022-11-01"))
    dates = sessions[first:].rename("forecast_date")
    d = assign(a,sessions,closes,first)
    d = pd.concat([d.drop(columns="title"),classify(d)],axis=1)
    own = aggregate(d,dates,15)
    exact = aggregate(d,dates,0)
    out = own.join(exact.add_suffix("_0900")).reset_index()
    if (len(out)!=917 or dates.max()!=pd.Timestamp("2026-06-30") or out.isna().any().any()
            or (out.n_count>out.n_count_0900).any()):
        raise ValueError("Invalid date support")
    common.atomic_parquet(OUTPUT,out)
    coverage = []
    for period, frame in out.groupby(out.forecast_date.dt.year.astype(str)+"H"+
                                     (1+out.forecast_date.dt.month.gt(6).astype(int)).astype(str)):
        s = d[d.forecast_date.isin(frame.forecast_date)]
        q = s[s.age.gt(.25) & ~s.duplicate]
        coverage.append(dict(period=period,dates=len(frame),available=int(frame.n_available.sum()),
                             articles=len(s),dropped_buffer=s.age.le(.25).sum(),
                             duplicate_titles=(s.age.gt(.25) & s.duplicate).sum(),
                             retained=len(q),spy=q.query_tickers.str.contains(r"(?:^|;)SPY(?:;|$)").sum(),
                             median_length=q.description.str.len().median(),
                             **{k+"_dates":frame["n_"+k].gt(0).sum() for k in THEMES}))
    csv(RESULTS/"coverage.csv",coverage)
    h = d.loc[d.age.gt(.25)&~d.duplicate]
    counts = h.groupby("forecast_date")[THEMES].sum().reindex(dates,fill_value=0)
    csv(RESULTS/"daily.csv",own[["n_count","n_available"]].join(counts).reset_index())
    common.atomic_json(RESULTS/"audit.json",dict(
        inputs={path.as_posix():common.sha256_file(path) for path in [ARTICLES, MANIFEST, cal.cal.CAL]},
        output=common.sha256_file(OUTPUT),complete_ticker_queries=36,dates=len(out),
        unique_ids=len(d),raw_query_rows=int(d.query_copy_count.sum()),retained=len(h),
        unavailable=out.loc[~out.n_available,"forecast_date"].astype(str).tolist(),
        primary_min_age_hours=float(h.age.min()),buffer_minutes=15,half_life_hours=12,
        version_safe=False, topics={k:int(h[k].sum()) for k in THEMES}))
    print(pd.DataFrame(coverage).to_string(index=False))


if __name__=="__main__":
    main()
