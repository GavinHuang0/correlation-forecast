"""Reconcile issuer, wire, syndication and SEC clocks. Retrospective diagnostics only."""
from pathlib import Path

import pandas as pd

from scripts import news5_filings as f
from scripts.forecast_transfer import csv, common


ROOT = Path("experiments/forecast_transfer/news/timing/disclosures")
LOCAL = Path("outputs/forecast_transfer/news/timing/disclosures")
CITI = "0001104659-24-079431"
# Manual reading of the documents linked in amendments.csv. Never use the review at an earlier date.
REVIEW = {
    "0000034088-24-000045": ("0000950103-24-006322", "supplement", "Dreyfus committee assignments"),
    "0001510295-24-000069": ("0001510295-24-000052", "supplement", "Mannen and Hennigan compensation"),
    "0001104659-24-128088": ("0001104659-24-080355", "supplement", "Chief medical officer succession"),
    "0000200406-25-000007": ("0000200406-25-000003", "format", "Sales display in results exhibit"),
    "0000050863-25-000037": ("0000050863-24-000173", "supplement", "Interim co-CEO compensation"),
    "0000002488-25-000089": ("0000002488-25-000064", "correction", "Vote outcome for officer liability proposal"),
    "0000093410-25-000130": ("0000950142-25-002041", "supplement", "Related-party Hess transaction"),
}


# Targeted follow-up of the 17 narrowest 5F candidates. Minute is the displayed
# syndicated copy's time. The source page and SEC document must match by event.
WIRES = {
    "0000200406-25-000152": ("2025-06-10 16:51 -0400", "Pinto elected to board",
        "https://markets.financialcontent.com/wss/article/bizwire-2025-6-10-johnson-and-johnson-elects-daniel-pinto-president-jpmorganchase-to-its-board-of-directors"),
    "0001104659-25-101579": ("2025-10-22 16:15 -0400", "Fraser elected chair",
        "https://www.nasdaq.com/press-release/jane-fraser-elected-chair-citis-board-directors-2025-10-22"),
    "0000100885-25-000345": ("2025-12-12 16:15 -0500", "Will elected to board",
        "https://www.nasdaq.com/press-release/union-pacific-appoints-will-board-directors-2025-12-12"),
    "0000078003-26-000085": ("2026-06-18 06:45 -0400", "CFO transition",
        "https://www.nasdaq.com/press-release/pfizer-announces-chief-financial-officer-transition-2026-06-18"),
}


def review_nonresults(sample):
    cases = pd.read_csv(f.ROOT / "candidates.csv")
    cases = cases[cases.report_lag.eq(0) & ~cases.protected & ~cases.recent_name]
    if len(cases) != 17 or not set(WIRES) <= set(cases.accession_no):
        raise ValueError("Different candidate sample")
    review = pd.DataFrame([(k, *vals) for k, vals in WIRES.items()],
                          columns=["accession_no", "local_clock", "topic", "syndicated_url"])
    cases = cases[["stock", "forecast_date", "accession_no"]].merge(
        sample[["stock", "accession_no", "accepted_at", "primary_document_url"]],
        on=["stock", "accession_no"], validate="1:1", how="left")
    if cases.accepted_at.isna().any():
        raise ValueError("Missing acceptance")
    cases = cases.merge(review, on="accession_no", how="left", validate="1:1")
    stamp = pd.to_datetime(cases.local_clock, format="%Y-%m-%d %H:%M %z", utc=True)
    local = stamp.dt.tz_convert(f.cal.ET).dt.strftime("%Y-%m-%d %H:%M %z")
    if not local.fillna("").eq(cases.local_clock.fillna("")).all():
        raise ValueError("Wire offset mismatch")
    cases["acceptance_minus_minute_seconds"] = (cases.accepted_at - stamp).dt.total_seconds()
    days, _ = f.calendar()
    later = stamp.dropna() + pd.Timedelta(minutes=31)
    assigned = f.cov.dates_for(later, days)
    cases["conservative_wire_date"] = pd.Series(assigned, index=later.index)
    return cases


def amendments(sample, history):
    rows = []
    for x in sample[sample.form.eq("8-K/A")].itertuples():
        expected, kind, topic = REVIEW[x.accession_no]
        previous = history[history.cik.eq(x.cik) & history.form.eq("8-K")
                           & history.report_date.eq(x.report_date) & history.accepted_at.lt(x.accepted_at)]
        if len(previous) != 1 or previous.iloc[0].accession_no != expected:
            raise ValueError("Amendment linkage requires source review")
        old = previous.iloc[0]
        rows.append(dict(stock=x.stock, original=expected, amendment=x.accession_no,
                         original_utc=old.accepted_at, amendment_utc=x.accepted_at,
                         held_over=x.knowledge_estimated, kind=kind, topic=topic,
                         original_url=old.primary_document_url, amendment_url=x.primary_document_url))
    return pd.DataFrame(rows)


def to_utc(dates, times):
    # Date and minute are local wall time. Do not assign a fixed winter offset in summer.
    naive = pd.to_datetime(dates + " " + times, format="%Y-%m-%d %H:%M")
    return naive.dt.tz_localize(f.cal.ET).dt.tz_convert("UTC")


def link_earnings(sample):
    r = pd.read_csv(f.REPORTS)
    r = r[r.reaction_date.between("2024-07-01", "2026-06-30")].copy()
    r["accession_no"] = r.sec_url.str.extract(r"(\d{10}-\d{2}-\d{6})-index\.htm$", expand=False)
    manual = r.stock.eq("C") & r.reported_date.eq("2024-07-12")
    if not r.accession_no.isna().equals(manual) or manual.sum() != 1:
        raise ValueError("Review missing 8-K links")
    r.loc[manual, "accession_no"] = CITI
    d = r.merge(sample, how="left", on=["stock", "accession_no"], validate="1:1")
    d["manual_link"] = d.accession_no.eq(CITI)
    cached = pd.to_datetime(d.accepted_et, utc=True)
    if (len(d) != 240 or d.accepted_at.isna().any() or not d.form.eq("8-K").all()
            or not (d.manual_link | cached.eq(d.accepted_at)).all()
            or not d.accepted_at_et.dt.strftime("%Y-%m-%d").eq(d.reported_date).all()
            or not d.results.eq(~d.manual_link).all()):
        raise ValueError("Earnings clock mismatch")
    d["published_minute_utc"] = to_utc(d.reported_date, d.publication_time_et)
    d["cutoff"] = to_utc(d.reaction_date, pd.Series("09:00", index=d.index))
    d["seconds_from_minute"] = (d.accepted_at - d.published_minute_utc).dt.total_seconds()
    d["sec_buffered"] = (d.knowledge_date + pd.Timedelta(minutes=30)).lt(d.cutoff)
    d["published_before"] = (d.published_minute_utc + pd.Timedelta(minutes=1)).le(d.cutoff)
    d["publication_source"] = d.publication_source.fillna("uncertain")
    d["forecast_date"] = pd.to_datetime(d.reaction_date)
    for target in f.frozen.CHOICES:
        panel = f.frozen.load(target)[f.KEY + ["protected"]]
        flags = d[f.KEY].merge(panel, on=f.KEY, how="left", validate="1:1")
        if flags.protected.dropna().eq(False).any() or (target.startswith("t1") and flags.protected.isna().any()):
            raise ValueError("Unprotected earnings date")
    return d


def summarize(d):
    delta = d.seconds_from_minute
    return dict(reports=len(d), stocks=d.stock.nunique(), minute_known=int(delta.count()),
                known_before_cutoff=int(d.published_before.sum()), sec_before_cutoff=int(d.accepted_at.lt(d.cutoff).sum()),
                sec_plus30_before=int(d.sec_buffered.sum()), sec_earlier_minute=int(delta.lt(0).sum()),
                sec_same_minute=int(delta.ge(0).mul(delta.lt(60)).sum()), sec_later_minute=int(delta.ge(60).sum()),
                sec_30min_from_start=int(delta.ge(1800).sum()),
                median_seconds_from_start=delta.median() if delta.notna().any() else None)


def main():
    sample, _ = f.load()
    fields = ["cik", "form", "accession_no", "accepted_at", "report_date", "primary_document_url",
              "filing_index_url", "first_seen_at", "ingested_at", "raw_sha256"]
    history = pd.read_parquet(f.fetch.obtain(), columns=fields,
                             filters=[("cik", "in", list(f.fetch.cik_map().values()))])
    history = history[history.accepted_at.le(sample.accepted_at.max())]
    keys = ["accession_no", "accepted_at", "cik", "form", "report_date"]
    sample = sample.merge(history, on=keys, how="left", validate="1:1")
    if sample.primary_document_url.isna().any() or set(sample[sample.form.eq("8-K/A")].accession_no) != set(REVIEW):
        raise ValueError("Missing documents or unreviewed amendments")
    for accession, clock in [(CITI, "2024-07-12 10:07:48"), ("0000200406-25-000003", "2025-01-22 06:35:57")]:
        if sample.loc[sample.accession_no.eq(accession), "accepted_at_et"].item() != pd.Timestamp(clock):
            raise ValueError("Mismatch with SEC index")
    d = link_earnings(sample)
    rows = [dict(source="all", **summarize(d))]
    for source, group in d.groupby("publication_source"):
        rows.append(dict(source=source, **summarize(group)))
    changes = amendments(sample, history)
    csv(ROOT / "nonresults.csv", review_nonresults(sample))
    csv(ROOT / "amendments.csv", changes)
    csv(ROOT / "clocks.csv", rows)
    csv(ROOT / "companies.csv", [dict(stock=s, **summarize(g)) for s, g in d.groupby("stock")])
    local = LOCAL / "matched.parquet"
    common.atomic_parquet(local, d)
    summary = dict(accessions=len(sample), held_over=int(sample.knowledge_estimated.sum()),
                   amendment_pairs=len(changes), first_seen=int(sample.first_seen_at.count()),
                   distinct_ingests=sample.ingested_at.nunique(), raw_hashes=int(sample.raw_sha256.count()),
                   ingest_after_sample=int(sample.ingested_at.gt(sample.accepted_at.max()).sum()),
                   primary_stocks=d[d.publication_source.isin(["issuer","wire"])].stock.nunique())
    files = [f.fetch.MANIFEST, f.REPORTS, f.ROOT / "candidates.csv", f.cal.CAL, local,
             Path("scripts/news5i_disclosures.py"), *ROOT.glob("*.csv")]
    common.atomic_json(ROOT / "audit.json", dict(summary=summary,
                      files={p.as_posix(): common.sha256_file(p) for p in sorted(files)}))
    print(summary)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
