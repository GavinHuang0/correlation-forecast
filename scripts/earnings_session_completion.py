"""Replay the 300-date archive with dated release-session updates only."""
from __future__ import annotations

import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import earnings_asof as ea
from scripts import earnings_notice_completion as dates
from scripts import earnings_notice_expansion as experiment
from scripts.earnings_asof import cal, common, contract, ex, news


ROOT = cal.RESULTS / "sessions"
OUTPUT = dates.OUTPUT.parent / "sessions"
OLD = dates.NEW
NEW = cal.DATA / "release_sessions.csv"
STOCKS = ("BA", "EOG", "MPC", "MU")
INPUTS = [ROOT / (ticker.lower() + ".csv") for ticker in STOCKS]
KEYS = dates.KEYS
FIELDS = dates.FIELDS
MODELS = ("prior", "timed", "history")
PAIRS = [
    ("prior", "base"), ("timed", "base"), ("timed", "prior"),
    ("timed", "date_only"), ("timed", "delay"), ("timed", "reversed"),
    ("history", "prior"), ("timed", "history"),
    ("prior_joint", "base"), ("timed_joint", "base"), ("timed_joint", "prior_joint"),
    ("timed_stock", "base"), ("timed_joint", "timed_stock"),
    ("timed_stock", "prior_stock"), ("timed", "articles"), ("articles", "prior"),
    ("timed_lag", "timed"), ("timed_lag", "prior_lag"), ("timed_lag", "base"),
    ("timed_stock_lag", "timed_stock"), ("timed_stock_lag", "prior_stock_lag"),
    ("timed_stock_lag", "base"),
]


def latest(rows):
    return rows.sort_values("available", kind="stable").drop_duplicates(KEYS, keep="last")


def match_updates(old, sources):
    """Require agreement on an already scheduled date. Do not move any report."""
    known = latest(old)
    gaps = known.loc[known.scheduled_date.ge(experiment.TEST_START) & known.release_session.eq("unknown")]
    rows = experiment.prepare(sources, stocks=set(STOCKS))
    if (rows.duplicated(KEYS).any() or rows.kind.eq("call").any()
            or rows.release_session.eq("unknown").any()):
        raise ValueError("Expected one explicit release session per stock and quarter")
    fields = KEYS + ["scheduled_date", "available", "source_url"]
    updates = rows.merge(gaps[fields].rename(columns={"available": "date_available",
                                                      "source_url": "date_url"}),
                         how="outer", on=KEYS + ["scheduled_date"], validate="1:1", indicator=True)
    if not updates.pop("_merge").eq("both").all():
        raise ValueError("Every update must match exactly one missing session and its scheduled date")
    # A preview may precede the date source. Keep the old date rollout fixed.
    updates["preview_available"] = updates.available
    updates["available"] = updates.available.where(updates.available.ge(updates.date_available),
                                                  updates.date_available)
    updates["available_at_utc"] = updates.available.dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return updates


def combine(old, updates):
    cols = FIELDS + ["scheduled", "available", "quarter"]
    # Order matters when date and session become eligible at the same midnight.
    return pd.concat([old[cols], updates[cols]], ignore_index=True).sort_values(
        ["stock", "available", "scheduled"], kind="stable").reset_index(drop=True)


def archive():
    if common.sha256_file(OLD) != common.load_json(dates.ROOT / "inputs.json")[OLD.as_posix()]:
        raise ValueError("Unexpected baseline calendar")
    old = dates.read_schedule(OLD)
    evidence = pd.concat([pd.read_csv(p, dtype=str) for p in INPUTS], ignore_index=True)
    updates = match_updates(old, evidence)
    if len(updates) != 30:
        raise ValueError("Expected the frozen 30 gaps")
    merged = combine(old, updates)
    common.atomic_text(NEW, merged[FIELDS].to_csv(index=False, lineterminator="\n"))
    replay = dates.read_schedule(NEW)
    pd.testing.assert_frame_equal(merged[FIELDS], replay[FIELDS])
    before = latest(old).set_index(KEYS).scheduled_date.sort_index()
    after = latest(replay).set_index(KEYS).scheduled_date.sort_index()
    pd.testing.assert_series_equal(before, after)
    return old, updates, replay


def historical_timing(old, reports):
    """Separate control. Infer only from four consistent, already public releases."""
    result = old.copy()
    reports = reports.sort_values("reported_date")
    for row in result[result.release_session.eq("unknown")].itertuples():
        limit = row.available.tz_convert(cal.ET).tz_localize(None).normalize() - pd.Timedelta(days=60)
        past = reports.loc[reports.stock.eq(row.stock) & reports.reported_date.le(limit), "session"].tail(4)
        if (len(past) == 4 and past.nunique() == 1 and
                past.isin(["pre-market", "post-market"]).all()):
            result.at[row.Index, "release_session"] = past.iloc[0]
    return result


def variants(old, updates, replay):
    reports = pd.read_csv(ex.EVENTS, usecols=ex.EVENT_FIELDS, parse_dates=["reported_date"])
    delayed = updates.assign(available=updates.available + pd.DateOffset(days=7))
    reverse = updates.assign(release_session=updates.release_session.map(
        {"pre-market": "post-market", "post-market": "pre-market"}))
    articles = updates[~updates.source_url.str.startswith("https://t.me/")]
    return {"prior": old, "timed": replay, "history": historical_timing(old, reports),
            "articles": combine(old, articles),
            "delay": combine(old, delayed), "reversed": combine(old, reverse)}


def previous_events(signals, filings, sessions):
    """Carry only yesterday's one-session announcement or overnight filing forward."""
    return {name: ea.recent_flags(notice.union(filings), sessions, length=1)
            for name, notice, _ in signals if name in ("prior", "timed")}


def forecast(calendars):
    sessions, daily, events, filing_days = experiment.forecast_inputs()
    # Timing changes replace earlier values. Unioning the flags would keep spurious windows.
    signals = {h: [(name, ea.schedule_flags(frame, sessions, h),
                    ea.schedule_flags(frame, sessions, h, radius=20)) for name, frame in calendars.items()]
               for h in (1, 5)}
    lag = previous_events(signals[1], filing_days, sessions)
    predictions = []
    for route in common.load_json(news.REGISTRY)["quantitative_models"]:
        h = 1 if route["target"].startswith("t1") else 5
        predictions.append(experiment.fit_schedules(
            route, sessions, daily, events, filing_days, signals[h],
            joint=("prior", "timed"), controls="timed", save=MODELS, previous_session=lag))
    pred = pd.concat(predictions, ignore_index=True)
    keys = list(contract.PREDICTION_KEYS)
    baseline = pd.read_parquet(dates.OUTPUT / "predictions.parquet").set_index(keys)
    checks = ["actual_fisher_z", "base", "date_only", "prior", "prior_joint", "prior_notice",
              *["prior_" + c for c in ea.UPDATED]]
    original = baseline[[c.replace("prior", "complete") for c in checks]].copy()
    original.columns = checks
    pd.testing.assert_frame_equal(pred.set_index(keys)[checks], original, rtol=1e-11, atol=1e-12)
    return pred


def write(name, data):
    common.atomic_text(ROOT / name, pd.DataFrame(data).to_csv(
        index=False, lineterminator="\n", float_format="%.8f"))


def audit(updates, replay, pred):
    reports = pd.read_csv(ex.EVENTS, dtype=str)
    reports["quarter"] = pd.to_datetime(reports.reported_date).dt.to_period("Q")
    coverage = experiment.coverage_by_report(reports, replay[FIELDS])
    write("all_stocks_ex_post_only.csv", coverage)
    write("alignment_ex_post_only.csv", experiment.alignment(pred, MODELS, "four", STOCKS))
    sessions = cal.sessions()
    cutoffs = sessions.tz_localize(cal.ET) + pd.Timedelta(hours=9)
    positions = sessions.get_indexer(updates.scheduled)
    if (positions < 4).any() or (positions + 1 >= len(sessions)).any():
        raise ValueError("Expected each supplemental date to be an in-range trading day")
    first = cutoffs.searchsorted(updates.available, side="right")
    # For a premarket report an unknown session also flags the next day.
    # For an after-close report it flags one unnecessary window at the front.
    updates = updates.copy()
    updates["first_cutoff"] = sessions[first]
    updates["cutoffs_through_release"] = positions - first + 1
    updates["known_by_first_candidate"] = first <= positions - 4
    for horizon in (1, 5):
        edge = positions + 1
        post = updates.release_session.eq("post-market").to_numpy()
        edge[post] = positions[post] - horizon + 1
        updates[f"extra_start_{horizon}"] = sessions[edge]
        updates[f"in_time_{horizon}"] = first <= edge
        target = "t1_etf" if horizon == 1 else "t2_etf"
        subset = pred[pred.target.eq(target)].set_index(["forecast_date", "stock"])
        found = subset.reindex(pd.MultiIndex.from_arrays([sessions[edge], updates.stock]))
        updates[f"scored_{horizon}"] = found.base.notna().to_numpy()
        updates[f"removed_{horizon}"] = (found.prior_notice.eq(1) & found.timed_notice.eq(0)).to_numpy()
    cols = [*KEYS, "scheduled_date", "date_available", "date_url", "notice_date", "preview_available",
            "available_at_utc", "first_cutoff", "source_url", "kind", "release_session",
            "cutoffs_through_release", "known_by_first_candidate",
            *[f"{field}_{h}" for h in (1, 5) for field in ("extra_start", "in_time", "scored", "removed")]]
    check = updates[cols].merge(coverage[KEYS + ["reported_date", "session", "status"]],
                                on=KEYS, how="left", validate="1:1")
    write("updates_ex_post_only.csv", check.sort_values(KEYS))
    changed = pred.loc[pred.prior_notice.ne(pred.timed_notice)].copy()
    changed["window_start"] = changed.forecast_date
    effects = []
    for h, prefix in [(1, "t1_"), (5, "t2_")]:
        dates_for_edge = check[["stock", f"extra_start_{h}", "release_session"]].rename(
            columns={f"extra_start_{h}": "window_start"})
        rows = changed.loc[changed.target.str.startswith(prefix)].merge(
            dates_for_edge, how="left", on=["stock", "window_start"], validate="m:1")
        if (rows.release_session.isna().any() or not rows.prior_notice.eq(1).all()
                or not rows.timed_notice.eq(0).all()):
            raise ValueError("Unexpected schedule change outside the ambiguous windows")
        for (target, session), group in rows.groupby(["target", "release_session"]):
            record = dict(target=target, release_session=session, changed_flags=len(group))
            for name in ("prior", "timed", "timed_lag", "prior_stock", "timed_stock", "timed_stock_lag"):
                deviation = group[name] - group.actual_fisher_z
                record[name + "_bias"] = deviation.mean()
                record[name + "_mse"] = deviation.pow(2).mean()
            effects.append(record)
    write("changed_windows_ex_post_only.csv", effects)


def main():
    old, updates, replay = archive()
    pred = forecast(variants(old, updates, replay))
    results, sectors = [], []
    for _, group in pred.groupby("target"):
        affected = group.stock.isin(STOCKS)
        for name, subset in [("all", group), ("four", group[affected]), ("others", group[~affected]),
                             ("ex_energy", group[group.sector.ne("Energy")])]:
            results.extend(ex.scores(subset, PAIRS, name))
        for stock in STOCKS:
            results.extend(ex.scores(group[group.stock.eq(stock)], [("timed", "prior")], stock))
        sectors.extend(ex.sector_results(group, [("timed", "prior"), ("timed", "base")], "all"))
    common.atomic_parquet(OUTPUT / "predictions.parquet", pred)
    write("scores.csv", results)
    write("sectors.csv", sectors)
    audit(updates, replay, pred)
    files = [*INPUTS, OLD, NEW, dates.ROOT / "inputs.json", dates.OUTPUT / "predictions.parquet",
             ex.EVENTS, ex.OUTPUT / "oracle_ex_post_only.parquet", cal.CAL, cal.FILINGS]
    common.atomic_json(ROOT / "inputs.json", {p.as_posix(): common.sha256_file(p) for p in files})
    table = pd.DataFrame(results)
    subset = table["sample"].eq("all") & table.model.eq("timed")
    print(table[subset][["target", "reference", "mse_gain_pct", "lo_pct", "hi_pct",
                         "folds_won"]].round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
