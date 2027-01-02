"""Time-filter EDGAR filings and issuer notices before evaluating saved forecasts."""
from __future__ import annotations

from functools import lru_cache
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import build_earnings_calendar as cal
from scripts import earnings_calendar_experiment as ex
from scripts.earnings_calendar_experiment import common, contract, news, legacy, stock_effects

RESULTS = cal.RESULTS / "asof"
OUTPUT = ex.OUTPUT.parent / "asof"
IR = cal.DATA / "ir/notices.csv"
WIRE = cal.DATA / "notices/advance_notices.csv"
ADDONS = [cal.RESULTS / "additional_notices.csv", cal.RESULTS / "flashes/schedules.csv",
          cal.RESULTS / "ir/extension.csv"]
DATE = ex.DATE
KNOWN = ["filing", "scheduled"]
MIX = DATE + KNOWN
UPDATED = ["observed_or_announced", "fallback13", "fallback52"]
PAIRS = [
    ("filings", "base"), ("schedule", "base"), ("known", "base"),
    ("filings", "stale"), ("after_close", "base"), ("delay60", "base"),
    ("delay0", "base"), ("schedule", "shifted"), ("date_only", "base"),
    ("calendar", "base"), ("calendar", "date_only"), ("calendar", "with_filings"),
    ("calendar", "with_schedule"), ("with_filings", "date_only"),
    ("with_schedule", "date_only"), ("stock_calendar", "base"),
    ("combined", "base"), ("combined", "stock_lexical"), ("combined", "joint_date"),
    ("combined", "stock_calendar"), ("combined", "no_notices"), ("combined", "no_filings"),
    ("combined", "control"), ("slow_combined", "joint_date"),
    ("updated", "base"), ("updated", "date_only"), ("updated", "calendar"),
    ("retire_only", "date_only"), ("updated", "retire_only"),
    ("updated_joint", "base"), ("updated_joint", "joint_date"), ("updated_joint", "combined"),
    ("updated_joint", "updated_stock"), ("updated_stock", "base"),
    ("updated_joint", "stock_lexical"), ("updated_joint", "updated"),
    ("updated", "without_timing"), ("updated", "initial"), ("slow_update", "date_only"),
    ("updated", "slow_update"), ("after_close_update", "date_only"),
    ("updated", "with_delayed_notices"),
]
CHECKS = [
    ("filings", "base"), ("schedule", "base"), ("calendar", "base"),
    ("calendar", "date_only"), ("combined", "base"), ("combined", "joint_date"),
    ("combined", "no_notices"), ("combined", "no_filings"),
    ("updated", "base"), ("updated", "date_only"), ("updated_joint", "base"),
    ("updated_joint", "joint_date"),
]


def dated_notices(extended=True):
    ir = pd.read_csv(IR, dtype=str).rename(columns={"ticker": "stock"})
    ir["release_session"] = ir.release_session.replace({"BMO": "pre-market", "AMC": "post-market"})
    wire = pd.read_csv(WIRE, dtype=str).rename(columns={
        "announced_at_utc": "available_at_utc", "release_date": "scheduled_date"})
    cols = ["stock", "available_at_utc", "scheduled_date", "release_session", "source_url"]
    sources = [ir[cols], wire[cols]]
    if extended:
        for path in ADDONS:
            source = pd.read_csv(path, dtype=str)
            available = pd.to_datetime(source.notice_date) + pd.Timedelta(days=1)
            source["available_at_utc"] = available.dt.tz_localize(cal.ET).dt.tz_convert("UTC").dt.strftime(
                "%Y-%m-%dT%H:%M:%SZ")
            sources.append(source[cols])
    rows = pd.concat(sources, ignore_index=True)
    rows["available"] = pd.to_datetime(rows.available_at_utc, utc=True).dt.tz_convert(cal.ET)
    rows["scheduled"] = pd.to_datetime(rows.scheduled_date)
    if not (rows.available.dt.tz_localize(None).lt(rows.scheduled).all() and
            rows.release_session.isin(["pre-market", "post-market", "unknown"]).all() and
            rows.stock.isin(cal.stocks()).all() and rows.scheduled_date.le(cal.END).all()):
        raise ValueError("Expected an advance issuer announcement")
    return rows


def schedule_flags(rows, sessions, horizon, shift=0, radius=0):
    """Latest notice known at each cutoff wins, even if an earlier schedule was wrong."""
    notices = rows.sort_values("available", kind="stable").copy()
    notices["quarter"] = notices.scheduled.dt.to_period("Q")
    next_version = notices.groupby(["stock", "quarter"]).available.shift(-1)
    dates = pd.DatetimeIndex(notices.scheduled) + pd.Timedelta(weeks=shift)
    before = sessions.searchsorted(dates)
    after = sessions.searchsorted(dates, side="right")
    start = np.where(notices.release_session.eq("post-market"), after, before)
    stop = np.where(notices.release_session.eq("unknown"), after, start)
    signals = set()
    for i, row in enumerate(notices.itertuples()):
        for pos in range(max(0, start[i] - horizon + 1 - radius), min(stop[i] + 1 + radius, len(sessions))):
            cutoff = sessions[pos].tz_localize(cal.ET) + pd.Timedelta(hours=9)
            if row.available < cutoff and (pd.isna(next_version.iloc[i]) or next_version.iloc[i] >= cutoff):
                signals.add((sessions[pos], row.stock))
    return pd.MultiIndex.from_tuples(sorted(signals), names=["forecast_date", "stock"])


def recent_flags(index, sessions, length=20):
    positions = sessions.get_indexer(index.get_level_values(0))
    if (positions < 0).any():
        raise ValueError("Expected a session day")
    dates = positions[:, None] + np.arange(1, 1 + length)
    row, offset = np.where(dates < len(sessions))
    return pd.MultiIndex.from_arrays([sessions[dates[row, offset]], index.get_level_values(1)[row]],
                                     names=index.names).unique()


def update_projections(x, prefix="", filing="filing", notice="scheduled", near="notice_nearby"):
    # Treat a known release window as a single signal, even when both channels fire.
    x[prefix + "observed_or_announced"] = x[[filing, notice]].max(axis=1)
    for lag in (13, 52):
        x[prefix + f"retire{lag}"] = x[f"date{lag}"] * (1 - x[[filing, filing + "_recent"]].max(axis=1))
        x[prefix + f"fallback{lag}"] = x[prefix + f"retire{lag}"] * (1 - x[near])


VARIANTS = {
    "without_timing": ("filing", "undated_session", "undated_session_near"),
    "initial": ("filing", "first", "first_near"),
    "slow_update": ("slow", "scheduled", "notice_nearby"),
    "after_close_update": ("prior", "scheduled", "notice_nearby"),
    "with_delayed_notices": ("filing", "delayed", "delayed_near"),
}


def filing_flags(filings, closes, delay_minutes=30, shift=0, previous_only=False):
    """All original item 2.02 filings accepted after the last close and available before 09:00.

    Does not use the retrospective calendar, cover-page report dates or future amendments.
    """
    days = closes.normalize().tz_localize(None)
    instant = pd.DatetimeIndex(filings.accepted_et)
    eligible = instant + pd.Timedelta(minutes=delay_minutes)
    cutoffs = days.tz_localize(cal.ET) + pd.Timedelta(hours=9)
    indices = cutoffs.searchsorted(eligible, side="right")
    valid = (indices > 0) & (indices + shift < len(days))
    prev = closes[np.maximum(indices - 1, 0)]
    valid &= instant >= prev
    if previous_only:
        valid &= instant.normalize() == prev.normalize()
    return pd.MultiIndex.from_arrays([days[indices[valid] + shift], filings.ticker.to_numpy()[valid]],
                                     names=["forecast_date", "stock"]).unique()


@lru_cache(maxsize=2)
def flags(horizon):
    rows = dated_notices()
    filings = cal.read_filings().loc[lambda f: f.form.eq("8-K")]
    # The exchange calendar includes shortened sessions and the overnight gap.
    closes = pd.DatetimeIndex([s["date"] + " " + s["close"] for s in
                               json.loads(cal.CAL.read_bytes())["sessions"]], tz=cal.ET)
    sessions = cal.sessions()
    result = {
        "filing": filing_flags(filings, closes),
        "notice_nearby": schedule_flags(rows, sessions, horizon, radius=20),
        "lagged": filing_flags(filings, closes, shift=1),
        "prior": filing_flags(filings, closes, previous_only=True),
        "fast": filing_flags(filings, closes, delay_minutes=0),
        "slow": filing_flags(filings, closes, delay_minutes=60),
        "scheduled": schedule_flags(rows, sessions, horizon),
        "shift": schedule_flags(rows, sessions, horizon, shift=4),
    }
    for name in ["filing", "slow", "prior"]:
        result[name + "_recent"] = recent_flags(result[name], sessions)
    for name, alternative in [
        ("undated_session", rows.assign(release_session="unknown")),
        ("first", dated_notices(extended=False)),
        ("delayed", rows.assign(available=rows.available + pd.Timedelta(days=7))),
    ]:
        result[name] = schedule_flags(alternative, sessions, horizon)
        result[name + "_near"] = schedule_flags(alternative, sessions, horizon, radius=20)
    return result


def arms(fixed):
    joint = fixed + news.LEXICAL
    return {
        "filings": ["filing"], "schedule": ["scheduled"], "stale": ["lagged"],
        "delay60": ["slow"], "delay0": ["fast"], "after_close": ["prior"],
        "shifted": ["shift"], "known": KNOWN, "date_only": DATE,
        "with_filings": DATE + ["filing"], "with_schedule": DATE + ["scheduled"],
        "calendar": MIX, "stock_calendar": fixed + MIX, "combined": joint + MIX,
        "joint_date": joint + DATE, "stock_lexical": joint, "no_notices": joint + DATE + ["filing"],
        "no_filings": joint + DATE + ["scheduled"], "control": joint + DATE + ["lagged", "shift"],
        "slow_combined": joint + DATE + ["slow", "scheduled"],
        "updated": UPDATED, "updated_stock": fixed + UPDATED, "updated_joint": joint + UPDATED,
        "retire_only": ["filing", "retire13", "retire52"],
        **{name: [name + "_" + col for col in UPDATED] for name in VARIANTS},
    }


def write(name, data):
    common.atomic_text(RESULTS / name, pd.DataFrame(data).to_csv(
        index=False, float_format="%.8f", lineterminator="\n"))


def audit(pred):
    """Only after all predictions are written, measure flags against actual reaction windows."""
    oracle = pd.read_parquet(ex.OUTPUT / "oracle_ex_post_only.parquet")
    keys = list(contract.PREDICTION_KEYS)
    scored = pred.merge(oracle[keys + ["observed_timed"]], on=keys, validate="1:1", how="left")
    if scored.observed_timed.isna().any():
        raise ValueError("Missing diagnostic labels")
    result = []
    for target, frame in scored.groupby("target"):
        observed = frame.observed_timed.eq(1)
        for key, flag in [
            ("filing", frame.filing.eq(1)), ("scheduled", frame.scheduled.eq(1)),
            ("either", frame[KNOWN].any(axis=1)), ("event", observed), ("outside", ~observed),
            ("updated", frame[UPDATED].any(axis=1)),
        ]:
            hits = (observed & flag).sum()
            ref = frame.loc[flag, "base"] - frame.loc[flag, "actual_fisher_z"]
            err = frame.loc[flag, "updated_joint"] - frame.loc[flag, "actual_fisher_z"]
            calendar = frame.loc[flag, "updated"] - frame.loc[flag, "actual_fisher_z"]
            result.append(dict(target=target, signal=key, flagged=flag.sum(), observed=observed.sum(),
                               hits=hits, precision=hits / flag.sum(), recall=hits / observed.sum(),
                               stocks=frame.loc[flag, "stock"].nunique(), active_bias_z=ref.mean(),
                               updated_bias_z=calendar.mean(), updated_joint_bias_z=err.mean(),
                               active_rmse_z=np.sqrt(ref.pow(2).mean()),
                               updated_rmse_z=np.sqrt(calendar.pow(2).mean()),
                               updated_joint_rmse_z=np.sqrt(err.pow(2).mean())))
    write("alignment_ex_post_only.csv", result)
    all_notices = dated_notices()
    all_notices["quarter"] = all_notices.scheduled.dt.to_period("Q")
    latest = all_notices.sort_values("available").drop_duplicates(["stock", "quarter"], keep="last")
    events = pd.read_csv(ex.EVENTS, usecols=ex.EVENT_FIELDS, dtype=str)
    events["quarter"] = pd.to_datetime(events.reported_date).dt.to_period("Q")
    # A firm can report twice within one calendar quarter (MU in 2016 and 2021).
    # Validate uniqueness only where there was a notice, and fail on any ambiguity there.
    notice_keys = latest[["stock", "quarter"]]
    events = events.merge(notice_keys, how="inner", on=["stock", "quarter"], validate="m:1")
    check = latest.merge(events, how="left", on=["stock", "quarter"], validate="1:1")
    check["match"] = check.reported_date.eq(check.scheduled_date)
    check["explicit"] = check.release_session.ne("unknown")
    check["same_session"] = check.explicit & check.release_session.eq(check.session)
    check["test"] = check.reported_date.ge("2024-01-01")
    check["test_timed"] = check.test & check.explicit
    check["test_match"] = check.test & check.match
    report = check.groupby("stock")[["match", "explicit", "same_session", "test",
                                      "test_timed", "test_match"]].sum()
    report.insert(0, "quarters", check.groupby("stock").size())
    report.insert(0, "notices", all_notices.groupby("stock").size())
    write("notice_coverage_ex_post_only.csv", report.reset_index())
    common.atomic_text(cal.DATA / "all_notices.csv", all_notices.sort_values(
        ["stock", "available", "scheduled"])[["stock", "available_at_utc", "scheduled_date",
            "release_session", "source_url"]].to_csv(index=False, lineterminator="\n"))


def main():
    sessions = cal.sessions()
    panel, _ = common.load_panel(common.load_protocol(), "RRES-C6")
    daily = news.features(panel, news.read_corpus()[0])
    events = pd.read_csv(ex.EVENTS, usecols=["stock", "reported_date"], parse_dates=["reported_date"])
    records, sectors, outputs = [], [], []
    for route in common.load_json(news.REGISTRY)["quantitative_models"]:
        h = 1 if route["target"].startswith("t1") else 5
        frame = ex.route_frame(route, sessions, daily)
        x = frame[[*news.KEYS, *news.LEXICAL]].copy()
        keys = pd.MultiIndex.from_frame(x[["forecast_date", "stock"]])
        for lag in (13, 52):
            x[f"date{lag}"] = keys.isin(legacy.report_windows(events, sessions, h, weeks=lag)).astype(float)
        for name, signal in flags(h).items():
            x[name] = keys.isin(signal).astype(float)
        update_projections(x)
        for variant, inputs in VARIANTS.items():
            update_projections(x, variant + "_", *inputs)
        pred = ex.fit(frame, x, contract.LONG_TEST_FOLDS, arms(stock_effects(x)))
        pred[list(flags(h)) + UPDATED] = x.loc[pred.index, list(flags(h)) + UPDATED]
        outputs.append(pred)
        for label, keep in [
            ("full", pred), ("ex_financials", pred.loc[pred.sector.ne("Financials")]),
            ("ex_energy", pred.loc[pred.sector.ne("Energy")]),
            ("later", pred.loc[pred.forecast_date.ge("2024-07-01")]),
        ]:
            records.extend(ex.scores(keep, PAIRS if label == "full" else CHECKS, label))
        sectors.extend(ex.sector_results(pred, CHECKS, "full"))
    forecasts = pd.concat(outputs, ignore_index=True)
    saved = pd.read_parquet(ex.OUTPUT / "predictions.parquet")
    cols = ["actual_fisher_z", "base", "date_only", "joint_date", "stock_lexical"]
    idx = list(contract.PREDICTION_KEYS)
    pd.testing.assert_frame_equal(forecasts.set_index(idx)[cols], saved.set_index(idx)[cols],
                                  rtol=1e-11, atol=1e-12)
    write("scores.csv", records)
    write("sectors.csv", sectors)
    common.atomic_parquet(OUTPUT / "predictions.parquet", forecasts)
    audit(forecasts)
    paths = [cal.FILINGS, IR, WIRE, *ADDONS, ex.RESULTS / "inputs.json",
             ex.OUTPUT / "predictions.parquet", ex.OUTPUT / "oracle_ex_post_only.parquet"]
    common.atomic_json(RESULTS / "inputs.json", {p.as_posix(): common.sha256_file(p) for p in paths})
    print(pd.DataFrame(records).query("sample == 'full' and model in ['updated','updated_joint','retire_only']")[
        ["target", "model", "reference", "mse_gain_pct", "lo_pct", "hi_pct", "folds_won"]].round(3).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
