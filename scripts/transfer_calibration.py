"""Reapply frozen earnings controls to chronological out-of-sample z forecasts."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import earnings_persistence as prior
from scripts.earnings_persistence import cal, common, contract, ea, earlier, ex, news

ROOT = Path("experiments/forecast_transfer/calibration")
KEYS = ["fold", "forecast_date", "sector", "stock"]
LABELS = ["actual_fisher_z", "actual_correlation"]
TEST = contract.LONG_TEST_FOLDS
START = pd.Timestamp("2022-11-30")
PEER = "t2_loo"
PEER_OUTPUT = prior.OUTPUT.parent / "peer_bias"
PEER_CORE = PEER_OUTPUT / "core/predictions.parquet"
HORIZONS = {target: (1 if target.startswith("t1") else 5) for target in contract.TARGETS}
OUTPUT_COLS = [*contract.PREDICTION_KEYS, *LABELS, "end_date", "event", "day1", "active", "prior"]


@lru_cache(maxsize=1)
def _sources():
    signatures = common.load_json(prior.ROOT / "inputs.json")
    peer = common.load_json(prior.ROOT.parent / "peer_bias/inputs.json")
    routes = {r["target"]: r for r in common.load_json(news.REGISTRY)["quantitative_models"]}
    for path in [cal.CAL, cal.FILINGS, earlier.NEW, ex.EVENTS, news.REGISTRY, PEER_CORE,
                 prior.OUTPUT / "predictions.parquet", prior.ROOT / "training.csv",
                 *{Path(r["prediction_artifact"]) for r in routes.values()}]:
        if common.sha256_file(path) != {**signatures, **peer}[path.as_posix()]:
            raise ValueError(f"Changed earnings input {path}")
    sessions = cal.sessions()
    closes = pd.DatetimeIndex([s["date"] + " " + s["close"] for s in
                               json.loads(cal.CAL.read_bytes())["sessions"]], tz=cal.ET)
    filings = cal.read_filings()
    days = ea.filing_flags(filings[filings.form.eq("8-K")], closes)
    schedule = earlier.dates.read_schedule(earlier.NEW)
    flags = {h: (ea.schedule_flags(schedule, sessions, h),
                 ea.schedule_flags(schedule, sessions, h, radius=20)) for h in (1, 5)}
    events = pd.read_csv(ex.EVENTS, usecols=["stock", "reported_date"], parse_dates=["reported_date"])
    return routes, sessions, events, days, flags


@lru_cache(maxsize=4)
def _history(target):
    horizon = HORIZONS[target]
    routes, sessions, _, _, _ = _sources()
    route = routes[target]
    df = pd.read_parquet(route["prediction_artifact"], filters=[
        ("target", "=", target), ("model", "=", route["model"])])
    df = df[df.forecast_date.ge(START)].sort_values(news.KEYS).reset_index(drop=True)
    positions = sessions.get_indexer(df.forecast_date)
    if (positions < 0).any() or df.forecast_date.max() > ex.LIMIT:
        raise ValueError("Forecast outside the frozen calendar")
    if (df.duplicated(news.KEYS).any() or not df.groupby("forecast_date").size().eq(30).all()
            or not df.groupby(["forecast_date", "sector"]).size().eq(6).all()):
        raise ValueError("Expected balanced 30-stock forecast history")
    df["end_date"] = sessions[positions + horizon - 1]
    df["active"] = df.predicted_fisher_z
    if target == PEER:
        refit = pd.read_parquet(PEER_CORE, columns=[*KEYS, "raw_lasso", "fisher_rth_lasso"])
        df = df.merge(refit, on=KEYS, how="left", validate="1:1")
        np.testing.assert_allclose(df.active, df.raw_lasso, rtol=1e-10, atol=1e-10)
    return df


@lru_cache(maxsize=2)
def _design(horizon):
    df = _history(f"t{1 if horizon == 1 else 2}_etf")
    _, sessions, events, days, flags = _sources()
    x, arms, _ = prior.design(df, sessions, events, days, flags, horizon)
    group = x.observed_or_announced.groupby([x.forecast_date, x.sector])
    x["peer_count"] = group.transform("sum") - x.observed_or_announced
    x["event"] = x[ea.UPDATED].max(axis=1).astype(bool)
    x["day1"] = x.notices1.astype(bool)
    sector = pd.get_dummies(df.sector, prefix="sector", drop_first=True, dtype=float)
    calendar, level = arms["fixed"], arms["level"]
    post = ["notices2" if horizon == 1 else "notices1"]
    by_sector = level + list(sector)
    joint = by_sector + ["peer_count"]
    variants = {"calendar": calendar, "post": calendar + post, "level": level + post,
                "sector": by_sector + post, "joint": joint + post, "joint0": joint}
    needed = [*news.KEYS, *level, "event", "day1", "notices1", "notices2", "notice_age",
              "peer_count", "scheduled", "notice_nearby", "filing", "filing_recent"]
    return pd.concat([x[needed], sector], axis=1), variants


def features(target):
    """Return aligned archived OOS history and ex-ante indicators, including calibration history."""
    df = _history(target)
    x, _ = _design(HORIZONS[target])
    if not df[news.KEYS].equals(x[news.KEYS]):
        raise ValueError("ETF and peer calendars differ")
    return df.copy(), x.copy()


def _align(df, forecasts, models):
    if not forecasts.columns.is_unique or len(set(models)) != len(models):
        raise ValueError("Duplicate model names")
    if "target" in forecasts and not forecasts.target.eq(df.target.iloc[0]).all():
        raise ValueError("Mixed or mismatched target")
    forecast = forecasts.loc[forecasts.forecast_date.ge(START), [*KEYS, *LABELS, *models]]
    if len(forecast) != len(df) or forecast.duplicated(KEYS).any():
        raise ValueError("Incomplete or duplicate forecast panel")
    matched = df[KEYS].merge(forecast, how="left", on=KEYS, validate="1:1")
    if not np.isfinite(matched[LABELS + models].to_numpy()).all():
        raise ValueError("Missing or unmatched forecast rows")
    np.testing.assert_allclose(matched[LABELS], df[LABELS], rtol=1e-10, atol=1e-10)
    if "active" in models:
        np.testing.assert_allclose(matched.active, df.active, rtol=1e-10, atol=1e-10)
    return matched[models]


def _fit(df, x, forecasts, variants, folds=TEST):
    """Solve each fold's OLS correction jointly across independent right-hand sides."""
    if not df.index.equals(x.index) or not df.index.equals(forecasts.index):
        raise ValueError("Misaligned calibration rows")
    raw = forecasts.to_numpy(dtype=float)
    labels = df.actual_fisher_z.to_numpy()
    frames = []
    for fold in folds:
        train, test = df.fold.lt(fold).to_numpy(), df.fold.eq(fold).to_numpy()
        ends = df.end_date[train]
        if (not train.any() or not test.any() or ends.isna().any()
                or ends.max() >= df.forecast_date[test].min()):
            raise ValueError(f"Empty fold or immature outcomes in {fold}")
        residual = labels[train, None] - raw[train]
        output = [forecasts.loc[test]]
        for suffix, cols in variants.items():
            design = x[cols].to_numpy(dtype=float)
            beta, _, rank, _ = np.linalg.lstsq(design[train], residual, rcond=None)
            if rank != len(cols):
                raise ValueError(f"Rank deficient {suffix} in {fold}")
            pred = raw[test] + design[test] @ beta
            output.append(pd.DataFrame(pred, index=df.index[test],
                                       columns=[f"{name}_{suffix}" for name in forecasts]))
        frames.append(pd.concat(output, axis=1))
    return pd.concat(frames)


@lru_cache(maxsize=4)
def _archived(target):
    path = (PEER_OUTPUT if target == PEER else prior.OUTPUT) / "predictions.parquet"
    col = ("fisher_rth_joint_d1" if target == PEER else
           "fixed_notices2" if HORIZONS[target] == 1 else "fixed_notices1")
    columns = [*contract.PREDICTION_KEYS, *LABELS, "base", col]
    return pd.read_parquet(path, columns=columns, filters=[("target", "=", target)]).rename(
        columns={"base": "active", col: "prior"})


def calibrate(target, forecasts, models):
    """Calibrate candidate z forecasts. Return 2024 H1–2026 H1 predictions on identical keys."""
    models = list(models)
    df, x = features(target)
    _, variants = _design(HORIZONS[target])
    names = [name + suffix for name in models for suffix in ["", *["_" + s for s in variants]]]
    if (len(set(names)) != len(names) or set(names).intersection(set(OUTPUT_COLS) - {"active"})
            or any(name.startswith("__") for name in models)):
        raise ValueError("Overlapping output names")
    aligned = _align(df, forecasts, models)
    # Independently replay the previous benchmark, including the refit anchor for five-session peers.
    aligned["__anchor"] = df.fisher_rth_lasso if target == PEER else df.active
    with threadpool_limits(limits=1):
        predictions = _fit(df, x, aligned, variants)
    check = "__anchor_joint" if target == PEER else "__anchor_post"
    archive = _archived(target)
    meta = df.loc[predictions.index, [*contract.PREDICTION_KEYS, *LABELS, "end_date", "active"]].copy()
    meta[["event", "day1"]] = x.loc[predictions.index, ["event", "day1"]]
    meta["prior"] = predictions[check]
    pd.testing.assert_frame_equal(meta[archive.columns].reset_index(drop=True), archive,
                                  rtol=1e-10, atol=1e-11)
    # Use the literal saved prior column to avoid numerical differences in comparisons.
    meta["prior"] = archive.prior.to_numpy()
    return pd.concat([meta[OUTPUT_COLS], predictions[[n for n in names if n != "active"]]],
                     axis=1).reset_index(drop=True)


def audit():
    rows = []
    for target in HORIZONS:
        df, x = features(target)
        name = "fisher_rth_lasso" if target == PEER else "active"
        model = name + ("_joint" if target == PEER else "_post")
        result = calibrate(target, df, [name])
        for fold in TEST:
            train = df.fold.lt(fold)
            test = result.loc[result.fold.eq(fold)]
            rows.append(dict(target=target, fold=fold, train=int(train.sum()), test=len(test),
                             last_label=df.end_date[train].max(), first_test=test.forecast_date.min(),
                             event=test.event.sum(), day1=test.day1.sum(), benchmark=model,
                             max_error=(test[model] - test.prior).abs().max()))
    common.atomic_text(ROOT / "replay.csv", pd.DataFrame(rows).to_csv(index=False, lineterminator="\n"))
    print(pd.DataFrame(rows).groupby("target").agg(
        rows=("test", "sum"), event=("event", "sum"), day1=("day1", "sum"), max_error=("max_error", "max")))


if __name__ == "__main__":
    audit()
