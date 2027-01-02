"""Replay the 279-report calendar with 21 dated issuer notices across eight stocks."""
from __future__ import annotations

import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import earnings_asof as ea, earnings_notice_expansion as prior
from scripts.earnings_asof import cal, common, contract, ex, news

ROOT = cal.RESULTS / "completion"
OUTPUT = prior.OUTPUT.parent / "completion"
OLD = cal.DATA / "expanded_with_timing.csv"
NEW = cal.DATA / "completed_with_timing.csv"
INPUTS = [ROOT / name for name in ("cop.csv", "finance_tech.csv", "health.csv", "industry.csv")]
FIELDS = prior.FIELDS + ["kind"]
KEYS = prior.NOTICE_KEYS
MODELS = ("prior", "issuer", "complete")
PAIRS = [
    ("prior", "base"), ("issuer", "base"), ("complete", "base"),
    ("issuer", "prior"), ("complete", "prior"), ("complete", "issuer"),
    ("complete", "date_only"), ("complete", "untimed"), ("complete", "delay"),
    ("complete", "shifted"), ("prior_joint", "base"), ("complete_joint", "base"),
    ("complete_joint", "prior_joint"), ("complete_stock", "base"),
    ("complete_joint", "complete_stock"),
    ("without_cop", "prior"), ("complete", "without_cop"),
    ("without_first_cop", "prior"), ("complete", "without_first_cop"),
]


def read_schedule(path):
    rows = pd.read_csv(path, dtype=str)
    rows["available"] = pd.to_datetime(rows.available_at_utc, utc=True).dt.tz_convert(cal.ET)
    rows["scheduled"] = pd.to_datetime(rows.scheduled_date)
    rows["quarter"] = rows.scheduled.dt.to_period("Q")
    return rows


def additions(old, sources):
    """Identify empty stock-quarters from the frozen schedule alone."""
    quarters = pd.period_range(prior.TEST_START, cal.END, freq="Q")
    expected = pd.MultiIndex.from_product([cal.stocks(), quarters], names=KEYS)
    gaps = expected.difference(pd.MultiIndex.from_frame(old[KEYS]))
    if len(gaps) != 21:
        raise ValueError("Expected 21 empty quarters in the prior schedule")
    rows = prior.prepare(sources, stocks=set(gaps.get_level_values("stock")))
    issuer = rows[rows.kind.eq("issuer")].copy()
    extra = rows[rows.kind.eq("preview")]
    if (issuer.duplicated(KEYS).any() or set(pd.MultiIndex.from_frame(issuer[KEYS])) != set(gaps)
            or extra.duplicated(KEYS).any() or len(rows) != len(issuer) + len(extra)):
        raise ValueError("Require one issuer date per gap and at most one timing supplement")
    timed = prior.augment_timing(issuer, extra)
    if len(timed) != len(rows):
        raise ValueError("Unresolved timing update")
    return issuer, timed


def archive():
    manifest = common.load_json(prior.ROOT / "inputs.json")
    if common.sha256_file(OLD) != manifest[OLD.as_posix()]:
        raise ValueError("The original schedule changed")
    old = read_schedule(OLD)
    sources = pd.concat([pd.read_csv(path, dtype=str) for path in INPUTS], ignore_index=True)
    issuer, timed = additions(old, sources)
    merged = pd.concat([old[FIELDS], timed[FIELDS]], ignore_index=True)
    merged = merged.sort_values(["stock", "available_at_utc", "scheduled_date"], kind="stable")
    common.atomic_text(NEW, merged.to_csv(index=False, lineterminator="\n"))
    return old, issuer, timed


def signal_sets(old, issuer, timed, sessions, horizon):
    # Quarter keys are disjoint. Later versions within each key take effect only
    # at the next eligible forecast, including supplementary timing information.
    def flags(rows, shift=0):
        return tuple(ea.schedule_flags(rows, sessions, horizon, shift=shift, radius=r) for r in (0, 20))

    existing = flags(old)
    yield "prior", *existing
    # Post-hoc concentration checks. Retain all stocks, folds and prior notices.
    cop = timed.stock.eq("COP")
    first_cop = cop & timed.quarter.eq(timed.loc[cop, "quarter"].min())
    for name, rows, shift in [
        ("issuer", issuer, 0),
        ("complete", timed, 0),
        ("untimed", issuer.assign(release_session="unknown"), 0),
        ("delay", timed.assign(available=timed.available + pd.DateOffset(days=7)), 0),
        ("shifted", timed, 4),
        ("without_cop", timed[~cop], 0),
        ("without_first_cop", timed[~first_cop], 0),
    ]:
        extra = flags(rows, shift)
        yield name, existing[0].union(extra[0]), existing[1].union(extra[1])


def forecast(old, issuer, timed):
    sessions, daily, events, filing_days = prior.forecast_inputs()
    # Both sector benchmarks use exactly the same decision times.
    flags = {h: list(signal_sets(old, issuer, timed, sessions, h)) for h in (1, 5)}
    exported = read_schedule(NEW)
    for h, arms in flags.items():
        complete = next(arm for arm in arms if arm[0] == "complete")
        for radius, actual in zip((0, 20), complete[1:]):
            expected = ea.schedule_flags(exported, sessions, h, radius=radius)
            if not actual.symmetric_difference(expected).empty:
                raise ValueError("Exported calendar does not reproduce the in-memory signals")
    predictions = []
    for route in common.load_json(news.REGISTRY)["quantitative_models"]:
        h = 1 if route["target"].startswith("t1") else 5
        predictions.append(prior.fit_schedules(
            route, sessions, daily, events, filing_days, flags[h],
            joint=("prior", "complete"), controls="complete", save=MODELS))
    pred = pd.concat(predictions, ignore_index=True)
    idx = list(contract.PREDICTION_KEYS)
    previous = pd.read_parquet(prior.OUTPUT / "predictions.parquet").set_index(idx)
    previous = previous.rename(columns=lambda c: c.replace("more_timing", "prior"))
    check = ["actual_fisher_z", "base", "date_only", "prior", "prior_notice",
             *["prior_" + s for s in ea.UPDATED]]
    pd.testing.assert_frame_equal(pred.set_index(idx)[check], previous[check], rtol=1e-11, atol=1e-12)
    return pred


def write(name, records):
    common.atomic_text(ROOT / name, pd.DataFrame(records).to_csv(
        index=False, lineterminator="\n", float_format="%.8f"))


def audit(issuer, pred):
    """Only after prediction, check each date, session and forecast window against the outcomes."""
    events = pd.read_csv(ex.EVENTS, dtype=str)
    events["quarter"] = pd.to_datetime(events.reported_date).dt.to_period("Q")
    all_reports = prior.coverage_by_report(events, read_schedule(NEW)[FIELDS])
    write("all_stocks_ex_post_only.csv", all_reports)
    cols = KEYS + ["notice_date", "scheduled_date", "release_session", "source_url",
                   "available_at_utc", "planned_time_et"]
    report = issuer[cols].rename(columns={"release_session": "issuer_session", "source_url": "issuer_url",
                                         "available_at_utc": "date_available_at_utc"})
    report = report.merge(all_reports[KEYS + ["reported_date", "session", "release_session", "status",
                                              "available_at_utc", "source_url"]],
                          on=KEYS, how="left", validate="1:1")
    report.rename(columns={"available_at_utc": "session_available_at_utc",
                           "source_url": "session_url"}, inplace=True)
    report["days_ahead"] = (pd.to_datetime(report.scheduled_date) - pd.to_datetime(report.notice_date)).dt.days
    report = report.merge(events[KEYS + ["reaction_date"]].loc[events.reported_date.ge(prior.TEST_START)],
                          on=KEYS, how="left", validate="1:1")
    sessions = cal.sessions()
    five = pred[pred.target.eq("t2_etf")].set_index(["forecast_date", "stock"])
    checks = []
    for row in report.itertuples():
        end = sessions.get_loc(pd.Timestamp(row.reaction_date))
        dates = sessions[end-4:end+1]
        window = five.reindex(pd.MultiIndex.from_product([dates, [row.stock]])).dropna(subset=["base"])
        entry = {"first_window_start": dates[0], "tested_windows": len(window)}
        for name in MODELS:
            entry[name + "_notice_hits"] = int(window[name + "_notice"].sum())
            entry[name + "_any_hits"] = int(window[[name + "_" + c for c in ea.UPDATED]].any(axis=1).sum())
        checks.append(entry)
    write("new_reports_ex_post_only.csv", pd.concat([report, pd.DataFrame(checks)], axis=1).sort_values(KEYS))
    write("alignment_ex_post_only.csv", prior.alignment(pred, MODELS, "eight", set(issuer.stock)))


def main():
    old, issuer, timed = archive()
    pred = forecast(old, issuer, timed)
    results, sectors = [], []
    for _, group in pred.groupby("target"):
        affected = group.stock.isin(issuer.stock)
        for name, subset in [("all", group), ("eight", group[affected]), ("others", group[~affected]),
                             ("ex_cop", group[group.stock.ne("COP")]),
                             ("ex_energy", group[group.sector.ne("Energy")])]:
            results.extend(ex.scores(subset, PAIRS, name))
        sectors.extend(ex.sector_results(group, [("complete", "prior"), ("complete", "base")], "all"))
    common.atomic_parquet(OUTPUT / "predictions.parquet", pred)
    write("scores.csv", results)
    write("sectors.csv", sectors)
    audit(issuer, pred)
    files = [*INPUTS, OLD, NEW, prior.ROOT / "inputs.json", prior.OUTPUT / "predictions.parquet",
             ex.EVENTS, ex.OUTPUT / "oracle_ex_post_only.parquet"]
    common.atomic_json(ROOT / "inputs.json", {p.as_posix(): common.sha256_file(p) for p in files})
    table = pd.DataFrame(results)
    subset = table["sample"].eq("all") & table.model.eq("complete")
    print(table[subset][["target", "reference", "mse_gain_pct", "lo_pct", "hi_pct",
                         "folds_won"]].round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
