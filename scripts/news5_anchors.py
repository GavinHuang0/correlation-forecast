"""5D supplement. Replay the reviewed 5A BLS examples against the first-release ledger."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path("experiments/forecast_transfer")
DEST = ROOT / "news/reference/anchors"
CASES = ROOT / "news/events/release_articles.csv"
ARTICLES = Path("outputs/forecast_transfer/news/routing/articles.parquet")
MACRO = ROOT / "macro/enhanced/matched.csv"
ZONE = "America/New_York"
TEXT_PIN = "7b7b8d0af7bb1134cd46b40e453eb4604f6aeffdcd581c7b5e0067e047399080"

# Independent reading of headline and bounded description. Relative language
# concerns the article's expectation, with no assumption about its survey vintage.
# Each row gives evidence type, comparison, conflict and a short review note.
REVIEW = {
    "eed06eaa68": ("print", "above", "none", "Monthly headline CPI alongside annual 3%."),
    "705cf4bf3b": ("annual", "above", "none", "Annual PPI 3.5% only."),
    "39cd822d28": ("annual", "below", "none", "Annual CPI 2.8% and core 3.1% in that context."),
    "5325ee3b18": ("unspecified_basis", "below", "none", "March rate 2.4% lacks an explicit comparison period."),
    "ea6e393e2b": ("qualitative", "below", "none", "Producer prices decline without a figure."),
    "e21ecd5a7e": ("annual", "below", "none", "Annual September CPI 3%."),
    "9c803fa6f2": ("qualitative", "below", "preview", "Headline comparison and a pending September release."),
    "e619997846": ("preview", "none", "none", "November CPI still pending in description."),
    "4443708975": ("reaction", "none", "preview", "Post-release market reaction with December data still pending."),
    "24e95a8113": ("reaction", "none", "preview", "Reaction only. Company moves and Fed odds are unrelated numbers."),
    "54d7830b82": ("print", "none", "preview", "Payroll headline and stale forecasts for jobs and unemployment."),
    "9cd1275e61": ("qualitative", "none", "opposite_market", "Wholesale prices rise. Futures directions disagree."),
    "32984433d7": ("unrelated", "none", "none", "ETF discussion mentions a trend without citing this release."),
    "399ab8694d": ("qualitative", "inline", "preview", "Headline comparison lacks basis and survey date. Description awaits release."),
    "33a31a4296": ("print", "none", "none", "Monthly CPI explicit. Core period inferred. Energy is a subcomponent."),
    "9324565208": ("qualitative", "above", "preview", "April jobs surprise in headline. Description awaits payrolls."),
    "3811be5fd1": ("print", "none", "none", "May payroll change and unemployment rate in headline."),
    "6af8f5a30a": ("qualitative", "none", "preview", "Historical rank only. Annual 4.2% is an expectation."),
    "340a6b89e6": ("preview", "none", "none", "Watching for PPI and claims. No release value."),
}

# Values transcribed independently of the ledger. Payroll counts normalized to thousands.
# A rate of unemployment is a level, whereas CPI and core CPI are monthly changes.
VALUES = {
    "eed06eaa68": [("description", "actual", "cpi", "2025-01", "percent", 0.5)],
    "54d7830b82": [
        ("headline", "actual", "nfp", "2026-02", "thousands", -92),
        ("description", "expectation", "nfp", "2026-02", "thousands", 55),
        ("description", "expectation", "unemployment", "2026-02", "percent", 4.3),
    ],
    "33a31a4296": [
        ("description", "actual", "cpi", "2026-03", "percent", 0.9),
        ("description", "inferred_period", "core_cpi", "2026-03", "percent", 0.2),
    ],
    "3811be5fd1": [
        ("headline", "actual", "nfp", "2026-05", "thousands", 172),
        ("headline", "actual", "unemployment", "2026-05", "percent", 4.3),
    ],
}


def check_clock(release_date, forecast_date, published):
    opening = pd.Timestamp(release_date + " 08:30", tz=ZONE)
    cutoff = pd.Timestamp(forecast_date + " 09:00", tz=ZONE)
    if not opening <= published < cutoff:
        raise ValueError("Article outside release window")
    return published < cutoff - pd.Timedelta(minutes=15)


def compare(value, ledger):
    field, role, indicator, month, unit, number = value
    row = ledger.loc[indicator]
    if (month, unit, "08:30") != (row.period, row.unit, row.release_time_et):
        raise ValueError("Incompatible period, unit or release clock")
    if row.consensus_date >= row.release_date:
        raise ValueError("Consensus must predate release")
    if role == "expectation":
        check = "same_estimate" if number == row.consensus else "different_estimate"
    elif role == "inferred_period":
        check = "conditional_match" if number == row.actual else "conditional_mismatch"
    elif role == "actual":
        check = "first_print_match" if number == row.actual else "first_print_mismatch"
    else:
        raise ValueError("Unknown evidence role")
    return dict(field=field, role=role, indicator=indicator, period=month, unit=unit,
                excerpt_value=number, first_print=row.actual, consensus_date=row.consensus_date,
                dated_consensus=row.consensus, release_id=row.release_id, check=check)


def build(cases, articles, macro):
    subset = cases.loc[cases.kind.ne("fed")]
    fields = ["article_id", "forecast_date", "publication", "model_text", "selected", "restored", "primary"]
    merged = subset.merge(articles[fields], on="article_id", validate="1:1", suffixes=("", "_route"))
    keys = merged.article_id.str[:10]
    hashes = sorted((a.article_id, hashlib.sha256(a.model_text.encode()).hexdigest())
                    for a in merged.itertuples())
    pin = hashlib.sha256(json.dumps(hashes).encode()).hexdigest()
    if len(subset) != len(REVIEW) or set(keys) != set(REVIEW) or pin != TEXT_PIN:
        raise ValueError("Candidate set or text changed. Re-review required.")
    rows, matches = [], []
    for a in merged.itertuples():
        if (a.publication != pd.Timestamp(a.published_et) or pd.Timestamp(a.forecast_date) != a.forecast_date_route
                or a.selected != (a.sectors > 0) or not a.primary):
            raise ValueError("Candidate timing or routing changed")
        early = check_clock(a.release_date, a.forecast_date, a.publication)
        key = a.article_id[:10]
        evidence, comparison, conflict, note = REVIEW[key]
        expected = {"preview": "stale_preview", "opposite_market": "opposite_market"}.get(conflict)
        if expected != (a.status if a.status in ("stale_preview", "opposite_market") else None):
            raise ValueError("Conflict disagrees with 5A. Review both assessments.")
        ledger = macro.loc[macro.release_date.eq(a.release_date)].set_index("indicator")
        if not ledger.index.is_unique:
            raise ValueError("Duplicate indicator on release date")
        if ledger.empty != (a.release_date == "2025-12-18"):
            raise ValueError("Unexpected first-release coverage")
        fields = [compare(v, ledger) for v in VALUES.get(key, [])]
        for item in fields:
            matches.append(dict(article_id=a.article_id, release_date=a.release_date, **item))
        n = sum(q["check"] == "first_print_match" for q in fields)
        rows.append(dict(article_id=a.article_id, release_date=a.release_date, kind=a.kind,
                         published_et=a.published_et, forecast_date=a.forecast_date, before_0845=early,
                         restored=a.restored, updated=a.updated, status_5a=a.status, evidence=evidence,
                         conflict=conflict, comparison=comparison, first_print_matches=n, note=note))
    return pd.DataFrame(rows), pd.DataFrame(matches)


def main():
    cases, claims = build(pd.read_csv(CASES), pd.read_parquet(ARTICLES), pd.read_csv(MACRO))
    strict = cases[cases.first_print_matches.gt(0)]
    summary = dict(candidates=len(cases), dates=cases.release_date.nunique(),
                   numeric_articles=len(strict), numeric_dates=strict.release_date.nunique(),
                   verified_values=int(strict.first_print_matches.sum()),
                   consistent_numeric_articles=int(strict.conflict.eq("none").sum()),
                   early_numeric_articles=int(strict.before_0845.sum()),
                   early_consistent_numeric=int((strict.before_0845 & strict.conflict.eq("none")).sum()),
                   comparisons_without_matched_print=int((cases.comparison.ne("none") &
                                                         cases.first_print_matches.eq(0)).sum()),
                   conflicts=int(cases.conflict.ne("none").sum()), text_pin=TEXT_PIN)
    DEST.mkdir(parents=True, exist_ok=True)
    for name, table in [("cases", cases), ("claims", claims)]:
        table.to_csv(DEST / f"{name}.csv", index=False, lineterminator="\n")
    (DEST / "audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
