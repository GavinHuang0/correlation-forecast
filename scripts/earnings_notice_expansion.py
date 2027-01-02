"""Extend the frozen 21-name schedule archive, preserving the original comparison."""
from __future__ import annotations

import json
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import earnings_asof as ea
from scripts.earnings_asof import cal, common, contract, ex, legacy, news, stock_effects

ROOT = cal.RESULTS / "expansion"
OUTPUT = ea.OUTPUT.parent / "expansion"
INPUTS = [ROOT / name for name in ("energy.csv", "health.csv", "industry.csv", "additional.csv")]
TIMING = ROOT / "timing.csv"
ORIGINAL = cal.DATA / "all_notices.csv"
EXPANDED = cal.DATA / "expanded_notices.csv"
NINE = frozenset("CVX DE EOG JNJ LMT MRK PFE SLB UNP".split())
NOTICE_KEYS = ["stock", "quarter"]
FIELDS = ["stock", "available_at_utc", "scheduled_date", "release_session", "source_url"]
SOURCES = ["issuer", "preview"]
TEST_START = "2024-01-01"
PAIRS = [
    ("previous", "base"), ("issuer", "base"), ("expanded", "base"),
    ("issuer", "previous"), ("expanded", "previous"), ("expanded", "issuer"),
    ("expanded", "date_only"), ("expanded", "delay"), ("expanded", "shifted"),
    ("previous_joint", "base"), ("expanded_joint", "base"),
    ("expanded_joint", "previous_joint"), ("expanded_joint", "expanded_stock"),
    ("more_timing", "expanded"), ("more_timing", "base"), ("more_timing", "previous"),
]


def prepare(rows, *, stocks=NINE):
    """Apply the date-only publication convention to new web evidence."""
    rows = rows.copy()
    if not set(rows.stock) <= stocks or not rows.kind.isin(SOURCES + ["call"]).all():
        raise ValueError("Invalid company or evidence type")
    if (rows[["stock", "notice_date", "scheduled_date", "release_session", "source_url",
              "kind", "detail"]].isna().any().any()
            or not rows.source_url.str.startswith("https://").all()
            or rows.duplicated(["stock", "source_url", "scheduled_date"]).any()
            or not rows.release_session.isin(["pre-market", "post-market", "unknown"]).all()
            or (rows.kind.eq("call") & rows.release_session.ne("unknown")).any()):
        raise ValueError("Incomplete, ambiguous or duplicate evidence")
    published = pd.to_datetime(rows.notice_date, format="%Y-%m-%d")
    rows["scheduled"] = pd.to_datetime(rows.scheduled_date, format="%Y-%m-%d")
    if not ((published < rows.scheduled) & rows.scheduled.between(cal.START, cal.END)).all():
        raise ValueError("Expected a strictly advance notice in the study window")
    rows["available"] = (published + pd.Timedelta(days=1)).dt.tz_localize(cal.ET)
    rows["available_at_utc"] = rows.available.dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    rows["quarter"] = rows.scheduled.dt.to_period("Q")
    # Preview and conference timestamps do not describe the planned release minute.
    rows["planned_time_et"] = rows.detail.where(rows.kind.eq("issuer")).str.extract(
        r"(?:publication around|results release at|Results scheduled for) (\d{2}:\d{2}) ET", expand=False)
    return rows


def usable(rows, previews=True):
    """Issuer dates supersede previews from the first cutoff when the issuer is known.

    An earlier preview remains in effect until that cutoff. A later preview
    cannot overwrite an issuer. Conference-call rows never enter the signal.
    """
    actual = rows[rows.kind.eq("issuer")]
    if not previews:
        return actual.copy()
    first = actual.groupby(NOTICE_KEYS).available.min().rename("first_issuer")
    joined = rows.join(first, on=NOTICE_KEYS)
    prior = joined.first_issuer.isna() | joined.available.lt(joined.first_issuer)
    keep = joined.kind.eq("issuer") | (prior & joined.kind.eq("preview"))
    return joined.loc[keep].drop(columns="first_issuer").copy()


def augment_timing(rows, extra):
    """Let a later, date-matched preview narrow an unknown session, leaving all dates intact."""
    primary = usable(rows).sort_values("available", kind="stable").copy()
    primary["next_notice"] = primary.groupby(NOTICE_KEYS).available.shift(-1)
    if not (extra.kind.eq("preview") & extra.release_session.ne("unknown")).all():
        raise ValueError("Only timed previews can support another notice")
    # Include existing timed previews suppressed by the issuer priority rule.
    ignored = rows[~rows.index.isin(primary.index) & rows.kind.eq("preview")
                   & rows.release_session.ne("unknown")]
    supplements = pd.concat([extra, ignored], ignore_index=True)
    baseline = primary.loc[primary.release_session.eq("unknown"),
                           ["stock", "scheduled_date", "available", "next_notice"]]
    candidates = supplements.merge(baseline.rename(columns={"available": "starts"}),
                                   on=["stock", "scheduled_date"], how="inner")
    if not set(extra.source_url) <= set(candidates.source_url):
        raise ValueError("Timing source needs a matching date with an unknown session")
    # Even if a preview is online first, require both publications before changing timing.
    candidates["available"] = candidates.available.where(
        candidates.available.ge(candidates.starts), candidates.starts)
    live = candidates[candidates.next_notice.isna() | candidates.available.lt(candidates.next_notice)].copy()
    live["available_at_utc"] = live.available.dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return pd.concat([primary[rows.columns], live[rows.columns]], ignore_index=True)


def archive():
    previous = ea.dated_notices()
    original = pd.read_csv(ORIGINAL, dtype=str)
    sort = lambda df: df[FIELDS].sort_values(FIELDS).reset_index(drop=True)
    pd.testing.assert_frame_equal(sort(original), sort(previous))
    if set(cal.stocks()) - set(previous.stock) != NINE:
        raise ValueError("Expected the original 21-name archive")
    additions = prepare(pd.concat([pd.read_csv(p, dtype=str) for p in INPUTS], ignore_index=True))
    timed = augment_timing(additions, prepare(pd.read_csv(TIMING, dtype=str)))
    if set(additions.stock) != NINE:
        raise ValueError("Missing issuer investigation")
    previous["kind"] = "issuer"
    previous["quarter"] = previous.scheduled.dt.to_period("Q")
    fields = FIELDS + ["available", "scheduled", "kind", "quarter"]
    releases = usable(additions)[fields]
    # The main archive has one row per eligible vintage. Optional timing refinements
    # are separate so a consumer cannot accidentally let them supersede a date.
    for filename, new in [(EXPANDED, releases), (cal.DATA / "expanded_with_timing.csv", timed[fields])]:
        exported = pd.concat([previous[fields], new], ignore_index=True).sort_values(
            ["stock", "available", "scheduled"], kind="stable")
        common.atomic_text(filename, exported[FIELDS + ["kind"]].to_csv(index=False, lineterminator="\n"))
    return previous, additions, timed


def signal_sets(previous, additions, timed, sessions, horizon):
    new = usable(additions)
    # New and original stocks are disjoint, so revisions cannot cross between the sets.
    scheduled = ea.schedule_flags(previous, sessions, horizon)
    nearby = ea.schedule_flags(previous, sessions, horizon, radius=20)
    yield "previous", scheduled, nearby
    for name, rows, shift in [
        ("issuer", usable(additions, previews=False), 0),
        ("expanded", new, 0),
        ("more_timing", timed, 0),
        ("delay", new.assign(available=new.available + pd.Timedelta(days=7)), 0),
        ("shifted", new, 4),
    ]:
        def flags(radius):
            return ea.schedule_flags(rows, sessions, horizon, shift=shift, radius=radius)
        yield name, scheduled.union(flags(0)), nearby.union(flags(20))


def score_route(route, previous, additions, timed, sessions, daily, events, filing_days):
    horizon = 1 if route["target"].startswith("t1") else 5
    return fit_schedules(route, sessions, daily, events, filing_days,
                         signal_sets(previous, additions, timed, sessions, horizon),
                         joint=("previous", "expanded"), controls="expanded",
                         save=("previous", "expanded", "more_timing"))


def fit_schedules(route, sessions, daily, events, filing_days, schedules, *, joint, controls, save,
                  previous_session=None):
    """Use the same history, controls and calibration on each set of notice flags."""
    horizon = 1 if route["target"].startswith("t1") else 5
    frame = ex.route_frame(route, sessions, daily)
    x = frame[[*news.KEYS, *news.LEXICAL]].copy()
    fixed = stock_effects(x)
    keys = pd.MultiIndex.from_frame(x[["forecast_date", "stock"]])
    x["filing"] = keys.isin(filing_days).astype(float)
    x["filing_recent"] = keys.isin(ea.recent_flags(filing_days, sessions)).astype(float)
    for lag in (13, 52):
        x[f"date{lag}"] = keys.isin(legacy.report_windows(events, sessions, horizon, weeks=lag)).astype(float)
    arms = {"date_only": ea.DATE}
    saved = []
    for name, scheduled, nearby in schedules:
        prefix = name + "_"
        x[prefix + "notice"] = keys.isin(scheduled).astype(float)
        x[prefix + "near"] = keys.isin(nearby).astype(float)
        ea.update_projections(x, prefix, "filing", prefix + "notice", prefix + "near")
        arms[name] = [prefix + col for col in ea.UPDATED]
        if name in joint:
            arms[name + "_joint"] = fixed + news.LEXICAL + arms[name]
        if name in save:
            saved.extend([prefix + "notice", *arms[name]])
    arms[controls + "_stock"] = fixed + arms[controls]
    for name, index in (previous_session or {}).items():
        feature = name + "_previous_event"
        x[feature] = keys.isin(index).astype(float)
        arms[name + "_stock"] = fixed + arms[name]
        arms[name + "_lag"] = arms[name] + [feature]
        arms[name + "_stock_lag"] = fixed + arms[name + "_lag"]
    result = ex.fit(frame, x, contract.LONG_TEST_FOLDS, arms)
    result[saved] = x.loc[result.index, saved]
    return result


def write(name, records):
    common.atomic_text(ROOT / name, pd.DataFrame(records).to_csv(
        index=False, lineterminator="\n", float_format="%.8f"))


def verify_previous(pred):
    saved = pd.read_parquet(ea.OUTPUT / "predictions.parquet").rename(
        columns={"updated": "previous", "updated_joint": "previous_joint", "scheduled": "previous_notice"})
    idx = list(contract.PREDICTION_KEYS)
    cols = ["actual_fisher_z", "base", "date_only", "previous", "previous_joint", "previous_notice"]
    pd.testing.assert_frame_equal(pred.set_index(idx)[cols], saved.set_index(idx)[cols],
                                  rtol=1e-11, atol=1e-12)


def coverage_by_report(events, archive_rows):
    """Audit the final vintage against each report, including uncovered quarters."""
    rows = archive_rows.copy()
    rows["quarter"] = pd.to_datetime(rows.scheduled_date).dt.to_period("Q")
    latest = rows.sort_values("available_at_utc", kind="stable").drop_duplicates(NOTICE_KEYS, keep="last")
    reports = events.loc[events.reported_date.ge(TEST_START),
                         NOTICE_KEYS + ["reported_date", "session", "publication_time_et", "publication_url"]]
    result = reports.merge(latest, on=NOTICE_KEYS, how="left", validate="1:1")
    result["status"] = "date and session"
    result.loc[result.release_session.eq("unknown"), "status"] = "date only"
    result.loc[result.release_session.isin(["pre-market", "post-market"]) &
               result.release_session.ne(result.session), "status"] = "session mismatch"
    result.loc[result.scheduled_date.ne(result.reported_date), "status"] = "date mismatch"
    result.loc[result.scheduled_date.isna(), "status"] = "no advance date"
    return result.sort_values(NOTICE_KEYS)


def audit(additions, timed, pred):
    """Release outcomes are used for coverage checks after fixing predictions."""
    events = pd.read_csv(ex.EVENTS, dtype=str)
    events = events.loc[events.reported_date.ge("2023-01-01")].copy()
    events["quarter"] = pd.to_datetime(events.reported_date).dt.to_period("Q")
    by_report = coverage_by_report(events, pd.read_csv(cal.DATA / "expanded_with_timing.csv", dtype=str))
    write("all_stocks_ex_post_only.csv", by_report)
    latest = usable(additions).sort_values("available", kind="stable").drop_duplicates(NOTICE_KEYS, keep="last")
    add = events.loc[events.stock.isin(NINE), NOTICE_KEYS + ["reported_date", "session", "publication_time_et"]].merge(
        latest[NOTICE_KEYS + ["notice_date", "scheduled_date", "release_session", "planned_time_et",
                              "kind", "source_url"]],
        on=NOTICE_KEYS, how="left", validate="1:1")
    narrowed = timed.sort_values("available", kind="stable").drop_duplicates(NOTICE_KEYS, keep="last")
    add = add.merge(narrowed[NOTICE_KEYS + ["scheduled_date", "release_session", "source_url"]].rename(
        columns={"release_session": "supplemented_session", "source_url": "supplemented_url"}),
        on=NOTICE_KEYS + ["scheduled_date"], how="left", validate="1:1")
    add["supplemented_timed"] = add.supplemented_session.isin(["pre-market", "post-market"])
    add["supplemented_match"] = add.supplemented_session.eq(add.session)
    add["days_ahead"] = (pd.to_datetime(add.scheduled_date) - pd.to_datetime(add.notice_date)).dt.days
    add["match"] = add.scheduled_date.eq(add.reported_date)
    add["timed"] = add.release_session.isin(["pre-market", "post-market"])
    add["session_match"] = add.timed & add.release_session.eq(add.session)
    add["call_only_evidence_available"] = pd.MultiIndex.from_frame(add[NOTICE_KEYS]).isin(
        pd.MultiIndex.from_frame(additions.loc[additions.kind.eq("call"), NOTICE_KEYS]))
    write("quarters_ex_post_only.csv", add.sort_values(NOTICE_KEYS))
    sample = add[add.reported_date.ge(TEST_START)].assign(
        issuer=lambda f: f.kind.eq("issuer"), preview=lambda f: f.kind.eq("preview"))
    stats = sample.groupby("stock")[["issuer", "preview", "match", "timed", "session_match",
                                    "supplemented_timed", "supplemented_match"]].sum()
    stats["missing"] = sample.groupby("stock").size() - stats.issuer - stats.preview
    stats["median_days_ahead"] = sample.groupby("stock").days_ahead.median()
    write("coverage.csv", stats.reset_index())
    rows = alignment(pred, ("previous", "expanded", "more_timing"), "nine", NINE)
    write("alignment_ex_post_only.csv", rows)


def alignment(pred, models, sample, stocks):
    oracle = pd.read_parquet(ex.OUTPUT / "oracle_ex_post_only.parquet")
    idx = list(contract.PREDICTION_KEYS)
    frame = pred.merge(oracle[idx + ["observed_timed"]], how="left", on=idx, validate="1:1")
    if frame.observed_timed.isna().any():
        raise ValueError("Missing outcome rows")
    rows = []
    for target, group in frame.groupby("target"):
        for label, subset in [("all", group), (sample, group[group.stock.isin(stocks)])]:
            actual = subset.observed_timed.eq(1)
            for model in models:
                signals = [model + "_" + col for col in ea.UPDATED]
                for source, flag in [("any", subset[signals].any(axis=1)),
                                     ("notice", subset[model + "_notice"].eq(1))]:
                    hits = (flag & actual).sum()
                    rows.append(dict(target=target, sample=label, model=model, source=source,
                                     observed=actual.sum(), flagged=flag.sum(), hits=hits,
                                     precision=hits / flag.sum() if flag.any() else None,
                                     recall=hits / actual.sum()))
    return rows


def forecast_inputs():
    sessions = cal.sessions()
    panel, _ = common.load_panel(common.load_protocol(), "RRES-C6")
    daily = news.features(panel, news.read_corpus()[0])
    events = pd.read_csv(ex.EVENTS, usecols=["stock", "reported_date"], parse_dates=["reported_date"])
    closes = pd.DatetimeIndex([s["date"] + " " + s["close"] for s in
                               json.loads(cal.CAL.read_bytes())["sessions"]], tz=cal.ET)
    filings = cal.read_filings()
    filing_days = ea.filing_flags(filings[filings.form.eq("8-K")], closes)
    return sessions, daily, events, filing_days


def main():
    previous, additions, timed = archive()
    sessions, daily, events, filing_days = forecast_inputs()
    pred = pd.concat([score_route(route, previous, additions, timed, sessions, daily, events, filing_days)
                      for route in common.load_json(news.REGISTRY)["quantitative_models"]], ignore_index=True)
    verify_previous(pred)
    records, by_sector = [], []
    for _, group in pred.groupby("target"):
        for sample, subset in [
            ("all", group), ("nine", group[group.stock.isin(NINE)]),
            ("original", group[~group.stock.isin(NINE)]),
            ("ex_energy", group[group.sector.ne("Energy")]),
        ]:
            records.extend(ex.scores(subset, PAIRS, sample))
        by_sector.extend(ex.sector_results(group, [("expanded", "previous"), ("expanded", "base")], "all"))
    write("scores.csv", records)
    write("sectors.csv", by_sector)
    common.atomic_parquet(OUTPUT / "predictions.parquet", pred)
    audit(additions, timed, pred)
    paths = [*INPUTS, TIMING, ORIGINAL, EXPANDED, cal.DATA / "expanded_with_timing.csv",
             ea.RESULTS / "inputs.json", ea.OUTPUT / "predictions.parquet",
             ex.EVENTS, ex.OUTPUT / "oracle_ex_post_only.parquet"]
    common.atomic_json(ROOT / "inputs.json", {p.as_posix(): common.sha256_file(p) for p in paths})
    table = pd.DataFrame(records)
    print(table[table["sample"].eq("all") & table.model.eq("expanded")][
        ["target", "model", "reference", "mse_gain_pct", "lo_pct", "hi_pct", "folds_won"]].round(3).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
