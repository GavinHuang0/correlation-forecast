"""Test corrections at forecast origins strictly after a past earnings signal."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import earnings_asof as ea, earnings_notice_expansion as expansion
from scripts import earnings_session_completion as earlier
from scripts.earnings_asof import cal, common, contract, ex, legacy, news, stock_effects

ROOT = cal.RESULTS / "persistence"
OUTPUT = earlier.OUTPUT.parent / "persistence"
WIDTHS = (1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30)
BANDS = ((1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 30))
DECAYS = {"half": 0.5, "one": 1, "two": 2, "three": 3, "five": 5}
BASES = ("fixed", "plain", "level", "adjusted")
SOURCE_WIDTHS = (1, 2, 5, 30)
KEYS = ["forecast_date", "stock"]


def write(name, rows):
    common.atomic_text(ROOT / name, pd.DataFrame(rows).to_csv(
        index=False, lineterminator="\n", float_format="%.9f"))


def previous_age(keys, signals, sessions):
    """Trading days since the latest strictly earlier cutoff with a signal.

    A new flag today does not erase yesterday's signal. This preserves precisely
    the completed study's lag-one feature. Missing forecast rows do not compress time.
    """
    origins = sessions.get_indexer(keys.get_level_values("forecast_date"))
    dates = sessions.get_indexer(signals.get_level_values("forecast_date"))
    stocks = keys.get_level_values("stock")
    if (origins < 0).any() or (dates < 0).any() or not sessions.is_monotonic_increasing:
        raise ValueError("Expected exchange sessions")
    ages = np.full(len(keys), np.inf)
    for ticker in stocks.unique():
        ix = np.flatnonzero(stocks == ticker)
        past = np.unique(dates[signals.get_level_values("stock") == ticker])
        loc = np.searchsorted(past, origins[ix], side="left") - 1
        valid = loc >= 0
        ages[ix[valid]] = origins[ix[valid]] - past[loc[valid]]
    return ages


def window_features(age):
    """One correction per origin from +1 through +k, or a decaying correction."""
    values = {f"w{k:02}": (age <= k).astype(float) for k in WIDTHS}
    for lo, hi in BANDS:
        values[f"bin{hi:02}"] = ((age >= lo) & (age <= hi)).astype(float)
    for name, half in DECAYS.items():
        values["decay_" + name] = np.where(age <= 30, np.exp2(-(age - 1) / half), 0.)
    values["late"] = ((age >= 31) & (age <= 32)).astype(float)
    return values


def design(frame, sessions, events, filings, flags, horizon):
    x = frame[[*news.KEYS]].copy()
    fixed = stock_effects(x)
    keys = pd.MultiIndex.from_frame(x[KEYS])
    x["filing"] = keys.isin(filings).astype(float)
    x["filing_recent"] = keys.isin(ea.recent_flags(filings, sessions)).astype(float)
    for weeks in (13, 52):
        window = legacy.report_windows(events, sessions, horizon, weeks=weeks)
        x[f"date{weeks}"] = keys.isin(window).astype(float)
    scheduled, nearby = flags[horizon]
    x["scheduled"] = keys.isin(scheduled).astype(float)
    x["notice_nearby"] = keys.isin(nearby).astype(float)
    ea.update_projections(x)
    # Even for a five-day target the lag starts at the one-day event flag.
    one_day = flags[1][0]
    signal = one_day.union(filings)
    age = previous_age(keys, signal, sessions)
    extra = window_features(age)
    extra["constant"] = np.ones(len(frame))
    for day in range(1, 5):
        extra[f"weekday{day}"] = (frame.forecast_date.dt.dayofweek == day).astype(float)
    extra["notice_age"] = previous_age(keys, one_day, sessions)
    for k in WIDTHS:
        extra[f"notices{k}"] = (extra["notice_age"] <= k).astype(float)
    since_filing = previous_age(keys, filings, sessions)
    for k in SOURCE_WIDTHS:
        extra[f"filings{k}"] = (since_filing <= k).astype(float)
    if not pd.MultiIndex.from_frame(frame[news.KEYS]).is_monotonic_increasing:
        raise ValueError("The placebo requires stocks in alphabetical order within sector")
    for k in SOURCE_WIDTHS:
        sectors = x.assign(flag=extra[f"w{k:02}"]).groupby(["forecast_date", "sector"], sort=False).flag
        extra[f"donor{k}"] = sectors.shift(-1).fillna(sectors.transform("first"))
    x = pd.concat([x, pd.DataFrame(extra, index=x.index)], axis=1)
    bases = {"plain": ea.UPDATED, "fixed": fixed + ea.UPDATED,
             "level": fixed + ea.UPDATED + ["constant"],
             "adjusted": fixed + ea.UPDATED + ["constant"] + [f"weekday{i}" for i in range(1, 5)]}
    arms = {}
    for base, controls in bases.items():
        arms[base] = controls
        for k in WIDTHS:
            arms[f"{base}_w{k:02}"] = controls + [f"w{k:02}"]
            if base in ("fixed", "level"):
                arms[f"{base}_notices{k}"] = controls + [f"notices{k}"]
        for name in DECAYS:
            arms[base + "_decay_" + name] = controls + ["decay_" + name]
        bins = []
        for _, end in BANDS:
            bins.append(f"bin{end:02}")
            if end > 1:
                arms[f"{base}_split{end:02}"] = controls + bins
    for column in ["late", *[f"{s}{k}" for s in ("filings", "donor") for k in SOURCE_WIDTHS]]:
        arms["fixed_" + column] = bases["fixed"] + [column]
    if set(arms).intersection(contract.PREDICTION_KEYS):
        raise ValueError("Model name collides with prediction key")
    return x, arms, age


def make_predictions():
    sessions, daily, events, filings = expansion.forecast_inputs()
    schedule = earlier.dates.read_schedule(earlier.NEW)
    flags = {h: (ea.schedule_flags(schedule, sessions, h),
                 ea.schedule_flags(schedule, sessions, h, radius=20)) for h in (1, 5)}
    predictions, training = [], []
    for route in common.load_json(news.REGISTRY)["quantitative_models"]:
        horizon = 1 if route["target"].startswith("t1") else 5
        frame = ex.route_frame(route, sessions, daily)
        features, arms, age = design(frame, sessions, events, filings, flags, horizon)
        fitted = ex.fit(frame, features, contract.LONG_TEST_FOLDS, arms)
        fitted["signal_age"] = age[fitted.index]
        fitted["notice_age"] = features.loc[fitted.index, "notice_age"]
        for fold in contract.LONG_TEST_FOLDS:
            train = frame.fold.lt(fold)
            training.append(dict(target=route["target"], fold=fold, train_rows=train.sum(),
                                 first_origin=frame.loc[train, "forecast_date"].min(),
                                 last_label=frame.loc[train, "end_date"].max(),
                                 first_test=frame.loc[frame.fold.eq(fold), "forecast_date"].min(),
                                 lag1_rows=features.loc[train, "w01"].sum()))
        predictions.append(fitted)
    pred = pd.concat(predictions, ignore_index=True)
    check_baseline(pred)
    write("training.csv", training)
    return pred


def check_baseline(pred):
    idx = list(contract.PREDICTION_KEYS)
    old = pd.read_parquet(earlier.OUTPUT / "predictions.parquet").set_index(idx)
    mapping = {"timed": "plain", "timed_lag": "plain_w01",
               "timed_stock": "fixed", "timed_stock_lag": "fixed_w01"}
    cols = ["actual_fisher_z", "actual_correlation", "base", *mapping.values()]
    pd.testing.assert_frame_equal(pred.set_index(idx)[cols], old.rename(columns=mapping)[cols],
                                  rtol=1e-11, atol=1e-12)


def pairs():
    rows = []
    for base in BASES:
        rows.append((base, "base"))
        day1 = base + "_w01"
        for k in WIDTHS:
            name = f"{base}_w{k:02}"
            rows.append((name, base))
            if k != 1:
                rows.append((name, day1))
            if k > 2:
                rows.append((name, base + "_w02"))
        last = day1
        for _, end in BANDS[1:]:
            name = f"{base}_split{end:02}"
            rows.extend([(name, base), (name, last), (name, base + "_w02")])
            last = name
        for decay in DECAYS:
            name = base + "_decay_" + decay
            rows.extend([(name, base), (name, day1), (name, base + "_w02")])
        for name in (day1, base + "_w02", base + "_decay_one", base + "_split02"):
            rows.append((name, "base"))
    rows.extend([("fixed_late", "fixed"), ("level", "fixed"), ("adjusted", "level"),
                 ("level", "fixed_w30"), ("level_w01", "fixed"), ("level_w02", "fixed"),
                 ("level_notices1", "fixed"), ("fixed_notices2", "fixed_w01")])
    for base in ("fixed", "level"):
        for k in WIDTHS:
            name = f"{base}_notices{k}"
            rows.extend([(name, base), (name, f"{base}_w{k:02}")])
            if k != 1:
                rows.append((name, base + "_notices1"))
    for k in SOURCE_WIDTHS:
        for name in ("filings", "donor"):
            rows.extend([(f"fixed_{name}{k}", "fixed"), (f"fixed_w{k:02}", f"fixed_{name}{k}")])
    return rows


def main():
    from scripts import earnings_persistence_analysis as analysis
    prior = common.load_json(earlier.ROOT / "inputs.json")
    for path in (earlier.NEW, cal.FILINGS, cal.CAL, ex.EVENTS):
        if common.sha256_file(path) != prior[path.as_posix()]:
            raise ValueError(f"Input changed since timing study: {path}")
    pred = make_predictions()
    common.atomic_parquet(OUTPUT / "predictions.parquet", pred)
    analysis.evaluate(pred)
    files = [earlier.ROOT / "inputs.json", earlier.OUTPUT / "predictions.parquet",
             earlier.NEW, cal.FILINGS, cal.CAL, ex.EVENTS, news.REGISTRY,
             *[Path(r["prediction_artifact"]) for r in common.load_json(news.REGISTRY)["quantitative_models"]]]
    common.atomic_json(ROOT / "inputs.json", {p.as_posix(): common.sha256_file(p) for p in files})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
