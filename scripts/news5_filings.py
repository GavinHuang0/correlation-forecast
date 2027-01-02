"""5F. Test whether time-filtered 8-K metadata covers gaps in archived issuer news."""
from pathlib import Path
import json

import pandas as pd

from scripts import (build_earnings_calendar as cal, earnings_asof, news5_filing_fetch as fetch,
                     news5_coverage as cov, selection_benchmark as frozen)
from scripts.forecast_transfer import common, csv

ROOT = Path("experiments/forecast_transfer/news/providers/filings")
OUT = Path("outputs/forecast_transfer/news/providers/filings")
ROUTER = OUT.parents[1] / "routing"
DAILY = ROUTER / "daily.parquet"
NAMES = ROUTER / "assignments.parquet"
SCHEDULE = cal.DATA / "release_sessions.csv"
REPORTS = cal.DATA / "events.csv"
KEY = ["forecast_date", "stock"]
THIN = ["EOG", "UNP", "GILD", "WFC", "QCOM"]
MONTHS = ["2024-10", "2025-04", "2025-10", "2026-04"]
SPECIFIC = {"1.01","1.02","1.03","1.05","2.01","2.03","2.04","2.05","2.06",
            "3.01","3.02","3.03","4.01","4.02","5.01"}
FLAGS = ["any_filing","results","other","management","agreements","specific",
         "overnight_other","overnight_specific","broad_disclosure","other_routine"]
COLUMNS = ["accession_no","cik","form","filing_date","report_date","accepted_at","accepted_at_et",
           "knowledge_date","acceptance_zone_basis","knowledge_estimated","knowledge_time_basis","items_raw"]


def load():
    paths = fetch.obtain()
    symbols = {v:k for k,v in fetch.cik_map().items()}
    d = pd.read_parquet(paths, columns=COLUMNS, filters=[("cik","in",list(symbols))])
    d = d.loc[d.accepted_at.between(pd.Timestamp(fetch.START,tz="UTC"),
                                   pd.Timestamp(fetch.END+" 09:00",tz=cal.ET), inclusive="left")].copy()
    d["stock"] = d.cik.map(symbols)
    if (d.accession_no.duplicated().any() or d.items_raw.isna().any() or
            not d.acceptance_zone_basis.eq("edgar_feed_stated_offset").all() or
            not d.form.isin(["8-K","8-K/A"]).all() or d.stock.nunique()!=30):
        raise ValueError("Unverified accession, issuer, form or clock")
    if not d.accepted_at.dt.tz_convert(cal.ET).dt.tz_localize(None).eq(d.accepted_at_et).all():
        raise ValueError("Archive timestamps disagree")
    later = pd.to_datetime(d.filing_date).gt(d.accepted_at_et.dt.normalize())
    if (not d.knowledge_estimated.eq(later).all() or
            not d.knowledge_time_basis.eq("next_business_day_dissemination").eq(later).all() or
            not d.knowledge_time_basis.eq("edgar_acceptance_proxy").eq(~later).all()):
        raise ValueError("Unexpected publication basis")
    held = (pd.to_datetime(d.filing_date) + pd.Timedelta("9h30min")).dt.tz_localize(cal.ET)
    effective = d.accepted_at.where(~later, held.dt.tz_convert("UTC"))
    if not effective.eq(d.knowledge_date).all() or (effective < d.accepted_at).any():
        raise ValueError("Inconsistent disclosure time")
    d["results"] = d.items_raw.str.split(",").map(lambda x:"2.02" in x)
    earlier = cal.read_filings()
    earlier = earlier[earlier.accepted_et.between(pd.Timestamp(fetch.START,tz="UTC"),
                              pd.Timestamp(fetch.END+" 09:00",tz=cal.ET), inclusive="left")]
    both = d[d.results].merge(earlier,left_on="accession_no",right_on="accession",how="outer",
                              validate="1:1",indicator=True)
    if (not both._merge.eq("both").all() or not both.accepted_et.eq(both.accepted_at).all()
            or not both.stock.eq(both.ticker).all()):
        raise ValueError("Mismatch with cached 2.02 accessions or timestamps")
    return d.sort_values("accepted_at").reset_index(drop=True), len(paths)


def classify(items):
    """A results filing can list additional items. Never claim it as new non-results coverage."""
    codes = set(items.split(","))
    results = "2.02" in codes
    mgmt = "5.02" in codes and not results
    deal = bool(codes & SPECIFIC) and not results
    other = bool(codes & {"7.01","8.01"}) and not (results or mgmt or deal)
    return dict(results=results, other=not results, management=mgmt, agreements=deal,
                specific=mgmt or deal, broad_disclosure=other,
                other_routine=not (results or mgmt or deal or other))


def calendar():
    rows = json.loads(cal.CAL.read_bytes())["sessions"]
    days = pd.DatetimeIndex([v["date"] for v in rows])
    closes = pd.DatetimeIndex([v["date"]+" "+v["close"] for v in rows],tz=cal.ET).tz_convert("UTC")
    return days, closes


def assign(raw,days,closes,delay=30,exact=False):
    d = raw[raw.form.eq("8-K") & ~(raw.knowledge_estimated & exact)].copy()
    d["available"] = d.knowledge_date + pd.Timedelta(minutes=delay)
    d["forecast_date"] = cov.dates_for(d.available, days)
    d = d[d.forecast_date.between("2024-07-01",fetch.END)].copy()
    idx = days.get_indexer(d.forecast_date)
    if min(idx)<=0: raise ValueError("No prior close")
    d["overnight"] = d.knowledge_date.ge(closes[idx-1])
    d["report_lag"] = (d.knowledge_date.dt.tz_convert(cal.ET).dt.tz_localize(None).dt.normalize()
                        -pd.to_datetime(d.report_date)).dt.days
    if d.report_lag.isna().any() or d.report_lag.lt(0).any():
        raise ValueError("Inspect report date")
    d["any_filing"] = True
    d["cutoff"] = (d.forecast_date + pd.Timedelta(hours=9)).dt.tz_localize(cal.ET).dt.tz_convert("UTC")
    if not d.available.lt(d.cutoff).all(): raise ValueError("Look-ahead")
    codes = pd.DataFrame([classify(s) for s in d.items_raw],index=d.index)
    d[codes.columns] = codes
    for field in ["other","specific"]:
        d["overnight_"+field]=d[field]&d.overnight
    return d


def panel(days):
    grid = pd.read_parquet(DAILY,columns=KEY+["sector","visible","direct"])
    if (len(grid)!=15030 or grid.duplicated(KEY).any() or grid.visible.gt(0).sum()!=5443):
        raise ValueError("Unexpected 5C grid")
    for col in ["visible","direct"]:
        grid[col] = grid[col].gt(0)
    rows = pd.read_csv(SCHEDULE)
    rows["available"] = pd.to_datetime(rows.available_at_utc,utc=True).dt.tz_convert(cal.ET)
    rows["scheduled"] = pd.to_datetime(rows.scheduled_date)
    scheduled = earnings_asof.schedule_flags(rows,days,1)
    grid["scheduled"] = pd.MultiIndex.from_frame(grid[KEY]).isin(scheduled)
    events = pd.read_csv(REPORTS,usecols=["reaction_date","stock"],parse_dates=["reaction_date"])
    actual = events.rename(columns={"reaction_date":"forecast_date"})
    grid["actual"] = pd.MultiIndex.from_frame(grid[KEY]).isin(pd.MultiIndex.from_frame(actual[KEY]))
    names = pd.read_parquet(NAMES,columns=["stock","visible","publication"])
    names = names[names.visible].sort_values("publication")
    grid["cutoff"] = (grid.forecast_date+pd.Timedelta("9h")).dt.tz_localize(cal.ET).dt.tz_convert("UTC")
    grid = pd.merge_asof(grid.sort_values("cutoff"),names[["publication","stock"]],left_on="cutoff",
                         right_on="publication",by="stock",allow_exact_matches=False,direction="backward")
    grid["recent_name"] = (grid.cutoff-grid.publication).le(pd.Timedelta("72h"))
    pilot = set(d for month in MONTHS for d in days[days.strftime("%Y-%m")==month][:10])
    grid["pilot"] = grid.forecast_date.isin(pilot) & grid.stock.isin(THIN)
    return grid.drop(columns=["cutoff","publication"])


def add_flags(grid,d):
    flags = d.groupby(KEY)[FLAGS].max()
    panel = grid.join(flags,on=KEY,validate="1:1")
    for col in FLAGS:
        panel[col] = panel[col].eq(True)
    return panel


def score(g,flag):
    hit = g[flag]
    extra = hit & ~g.visible
    outside = extra & ~g.scheduled & ~g.results
    return dict(stock_days=len(g),mentions=int(g.visible.sum()),filing_days=int(hit.sum()),
                with_mention=int((hit&g.visible).sum()),increment=int(extra.sum()),
                no_tag_or_mention=int((hit&~g.direct).sum()),
                outside_results=int(outside.sum()),
                outside_protected=int((outside&~g.protected).sum()),
                no_recent_name=int((outside&~g.recent_name).sum()),
                scheduled=int((hit&g.scheduled).sum()),reaction=int((hit&g.actual).sum()),
                combined_share=(hit|g.visible).mean(),extra_share=extra.mean())


def main():
    raw,parts = load()
    days,closes = calendar()
    grid = panel(days)
    slices = {k:frozen.load(k)[KEY+["protected"]] for k in frozen.CHOICES}
    rows,groups = [],[]
    for delay,exact in [(0,False),(15,False),(30,False),(60,False),(30,True)]:
        d = assign(raw,days,closes,delay,exact)
        marks = add_flags(grid,d)
        for target,keys in slices.items():
            p = keys.merge(marks,on=KEY,how="left",validate="1:1")
            if p.isna().any().any(): raise ValueError("Incomplete joint grid")
            for flag in FLAGS:
                rows.append(dict(target=target,minutes=delay,exact_only=exact,kind=flag,
                                 **score(p,flag)))
            if target=="t1_etf" and delay==30 and not exact:
                main_day = p
                primary = d
                for key,sets in [("sector",p.groupby("sector")),("stock",p.groupby("stock")),
                                 ("pilot",[("five_thin",p[p.pilot])])]:
                    for name,g in sets:
                        for flag in ["any_filing","results","other","specific","overnight_specific"]:
                            groups.append(dict(group=key,value=name,kind=flag,**score(g,flag)))
    selected = subjects(raw)
    stats = dict(issuer_count=raw.stock.nunique(),table_parts=parts,
                 source_accessions=len(raw),source_results=int(raw.results.sum()),
                 exact_earnings_match=int(raw.results.sum()),held_over=int(raw.knowledge_estimated.sum()),
                 excluded_amendments=int(raw.form.ne("8-K").sum()),assigned=len(primary),
                 assigned_held=int(primary.knowledge_estimated.sum()),combined_rows=sum(map(len,slices.values())),
                 actual_days=int(main_day.actual.sum()),scheduled_days=int(main_day.scheduled.sum()),
                 same_day_calendar=int((main_day.scheduled&main_day.actual).sum()),
                 results_during_reaction=int((main_day.results&main_day.actual).sum()),
                 overnight_results=int((primary.results&primary.overnight).sum()))
    # Keep retrospective diagnostics, including actual earnings dates, out of the candidate panel.
    common.atomic_parquet(OUT/"flags.parquet",main_day[KEY+["scheduled"]+FLAGS].sort_values(KEY).reset_index(drop=True))
    common.atomic_parquet(OUT/"events.parquet",primary)
    extra = main_day[main_day.overnight_specific & ~main_day.results & ~main_day.scheduled & ~main_day.visible]
    review = primary[primary.overnight_specific].merge(
        extra[KEY+["sector","protected","recent_name"]], on=KEY,validate="m:1")
    if len(review)!=len(extra):
        raise ValueError("Separate multiple disclosures before counting ages")
    review = review[KEY+["sector","accession_no","items_raw","accepted_at","report_date",
                           "report_lag","protected","recent_name"]].sort_values(KEY)
    stats.update(overnight_candidates=len(review),same_day=int(review.report_lag.eq(0).sum()),
                 lag_at_least_three=int(review.report_lag.ge(3).sum()))
    ROOT.mkdir(parents=True,exist_ok=True)
    files = [DAILY,NAMES,SCHEDULE,REPORTS,cal.FILINGS,cal.CAL,fetch.MANIFEST,
             Path("scripts/news5_filings.py"),Path("scripts/news5_filing_fetch.py"),
             OUT/"events.parquet",OUT/"flags.parquet",frozen.MANIFEST,*(frozen.DATA/(k+".csv") for k in slices)]
    for name,t in [("coverage",rows),("groups",groups),("sources",selected),("candidates",review)]:
        path = ROOT/(name+".csv")
        csv(path,t)
        files.append(path)
    common.atomic_json(ROOT/"audit.json",dict(**stats,revision=fetch.REVISION,
                     files={p.as_posix():common.sha256_file(p) for p in files}))
    print(stats)
    print(pd.DataFrame(rows).query("target=='t1_etf' and minutes==30 and not exact_only").to_string(index=False))


def subjects(raw):
    return raw.groupby("stock").agg(issuer_cik=("cik","first"),accessions=("accession_no","size"),
                    amendments=("form",lambda s:s.ne("8-K").sum()),earnings_matches=("results","sum"),
                    held=("knowledge_estimated","sum")).reset_index()


if __name__=="__main__":
    main()
