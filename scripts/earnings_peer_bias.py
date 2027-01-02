"""Chronological calibration and post-earnings tests for five-session peer correlation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import earnings_persistence as prev
from scripts.peer_core_transform import RTH
from scripts.earnings_persistence import cal, common, contract, ea, earlier, ex, news

ROOT = prev.ROOT.parent / "peer_bias"
OUTPUT = prev.OUTPUT.parent / "peer_bias"
PANEL = Path("data/features/quant/training_v2/modeling_panel.parquet")
CORE = OUTPUT / "core/predictions.parquet"
TARGET = "t2_loo"
FOLDS = contract.LONG_TEST_FOLDS
KEYS = ["fold", "forecast_date", "sector", "stock"]
LABELS = ["actual_fisher_z", "actual_correlation"]
# Post windows are forecast starts after a notice-identified reaction session.
POST = {"": [], "_d1": ["notices1"], "_d2": ["notices2"], "_d30": ["notices30"],
        "_other": ["other_d1"]}
ROLLING = (21, 63, 126)
REFITS = ["raw_ols", "fisher_ols", "fisher_lasso", "rth_ols", "rth_lasso",
          "fisher_rth_ols", "fisher_rth_lasso"]
RAW_CHECK = ("fixed", "level", "regular", "fisher_rth_level", "fisher_rth_basket",
             "fisher_rth_sector", "fisher_rth_joint")
FULL_DAY = ["loo_rc_d", "loo_rc_w", "loo_rc_m"]


def write(name, rows):
    common.atomic_text(ROOT / name, pd.DataFrame(rows).to_csv(
        index=False, lineterminator="\n", float_format="%.9f"))


def history():
    prior = common.load_json(prev.ROOT / "inputs.json")
    route, = [r for r in common.load_json(news.REGISTRY)["quantitative_models"] if r["target"] == TARGET]
    archive = Path(route["prediction_artifact"])
    sources = [archive, news.REGISTRY, earlier.NEW, cal.CAL, cal.FILINGS, ex.EVENTS]
    for path in sources:
        if common.sha256_file(path) != prior[path.as_posix()]:
            raise ValueError(f"Input changed since post-earnings experiment: {path}")
    training = prev.ROOT / "training.csv"
    first = pd.read_csv(training).query("target == @TARGET and fold == 'fold_09'").first_origin.item()
    df = pd.read_parquet(archive, filters=[("target", "=", TARGET), ("model", "=", route["model"])])
    df = df.loc[df.forecast_date.ge(first)].sort_values(news.KEYS).reset_index(drop=True)
    sessions = cal.sessions()
    positions = sessions.get_indexer(df.forecast_date)
    if (positions < 0).any() or df.forecast_date.max() > ex.LIMIT:
        raise ValueError("Unexpected forecast outside the frozen archive")
    df["end_date"] = sessions[positions + 4]
    if (df.duplicated(news.KEYS).any() or not df.groupby("forecast_date").size().eq(30).all()
            or not df.groupby(["forecast_date", "sector"]).size().eq(6).all()):
        raise ValueError("Expected balanced six-stock sectors")
    inputs = ["vix_lag1", "lagged_sector_return_dispersion", "sector_lagged_realized_volatility", *RTH, *FULL_DAY]
    past = pd.read_parquet(PANEL, columns=[*news.KEYS, "asof_session", *inputs])
    df = df.merge(past, on=news.KEYS, how="left", validate="one_to_one")
    if not (df.asof_session < df.forecast_date).all() or not np.isfinite(df[inputs]).all().all():
        raise ValueError("Incomplete or immature market inputs")
    core = pd.read_parquet(CORE, columns=[*KEYS, "raw_lasso", *REFITS])
    df = df.merge(core, on=KEYS, how="left", validate="one_to_one")
    np.testing.assert_allclose(df.predicted_fisher_z, df.raw_lasso, atol=1e-10, rtol=1e-10)
    sources += [prev.ROOT / "inputs.json", training, prev.OUTPUT / "predictions.parquet", PANEL, CORE]
    return df, sessions, sources


def design(df, sessions):
    schedule = earlier.dates.read_schedule(earlier.NEW)
    flags = {h: (ea.schedule_flags(schedule, sessions, h),
                 ea.schedule_flags(schedule, sessions, h, radius=20)) for h in (1, 5)}
    events = pd.read_csv(ex.EVENTS, usecols=["stock", "reported_date"], parse_dates=["reported_date"])
    closes = pd.DatetimeIndex([s["date"] + " " + s["close"] for s in
                               json.loads(cal.CAL.read_bytes())["sessions"]], tz=cal.ET)
    filings = cal.read_filings()
    filing_days = ea.filing_flags(filings[filings.form.eq("8-K")], closes)
    x, arms, _ = prev.design(df, sessions, events, filing_days, flags, 5)
    groups = [df.forecast_date, df.sector]
    # The current-day stock and sector forecasts are available at the same cutoff.
    x["z"] = df.predicted_fisher_z - 0.8
    x["square"] = x.z ** 2
    x["sector_z"] = x.z.groupby(groups).transform("mean")
    x["all_z"] = x.z.groupby(df.forecast_date).transform("mean")
    x["vix"] = np.log(df.vix_lag1)
    x["vol"] = np.log1p(100 * df.sector_lagged_realized_volatility)
    x["dispersion"] = np.log1p(100 * df.lagged_sector_return_dispersion)
    x["peer_count"] = x.observed_or_announced.groupby(groups).transform("sum") - x.observed_or_announced
    other = x.notices1.groupby(groups)
    x["other_d1"] = other.shift(-1).fillna(other.transform("first"))
    for col in RTH:
        x["gap_" + col[-1]] = np.arctanh(df[col].clip(-.995, .995)) - df.predicted_fisher_z
    for col in FULL_DAY:
        x["full_" + col[-1]] = np.arctanh(df[col].clip(-.995, .995)) - df.predicted_fisher_z
    np.testing.assert_allclose(x.gap_w, df.persistence_fisher_z - df.predicted_fisher_z, atol=1e-9)
    x["sector_relative"] = x.sector_z - x.all_z
    recent = df.persistence_fisher_z
    x["recent_relative"] = recent.groupby(groups).transform("mean") - recent.groupby(df.forecast_date).transform("mean")
    x["common_gap"] = x.gap_w.groupby(df.forecast_date).transform("mean")
    sectors = pd.get_dummies(df.sector, prefix="sector", drop_first=True, dtype=float)
    x = pd.concat([x, sectors], axis=1)
    fixed, level = arms["fixed"], arms["level"]
    curve = level + ["z", "square"]
    sector = level + list(sectors)
    relative = sector + ["sector_relative", "recent_relative"]
    regular = level + ["gap_d", "gap_w", "gap_m"]
    # Competing explanations use identical stock controls and contemporaneous calendar.
    models = {
        "fixed": fixed, "level": level, "sector_level": sector,
        "linear": level + ["z"], "curve": curve,
        "curve_sector": curve + list(sectors),
        "curve_scale": curve + ["sector_z", "all_z"],
        "market": level + ["vix", "vol", "dispersion"],
        "basket": level + ["peer_count"], "curve_basket": curve + ["peer_count"],
        "curve_market": curve + ["vix", "vol", "dispersion"],
        "lag5": level + ["gap_w"], "lag21": level + ["gap_m"], "regular": regular,
        "full_day": level + ["full_d", "full_w", "full_m"],
        "regular_fixed": fixed + ["gap_d", "gap_w", "gap_m"],
        "regular_basket": regular + ["peer_count"],
        "sector_pred": sector + ["sector_relative"], "sector_recent": sector + ["recent_relative"],
        "relative": relative, "relative_common": relative + ["common_gap"],
        "relative_basket": relative + ["common_gap", "peer_count"],
        "regular_relative": regular + list(sectors) + ["sector_relative", "recent_relative", "common_gap"],
        "regular_joint": regular + list(sectors) + ["sector_relative", "recent_relative", "common_gap", "peer_count"],
        "fisher_fixed": fixed, "fisher_level": level, "fisher_basket": level + ["peer_count"],
        "ols_level": level, "fisher_ols_level": level,
        "rth_level": level, "rth_ols_level": level,
        "fisher_rth_level": level, "fisher_rth_ols_level": level,
        "fisher_rth_fixed": fixed, "fisher_rth_sector": sector,
        "fisher_rth_basket": level + ["peer_count"],
        "fisher_rth_joint": sector + ["peer_count"],
    }
    return x, models


def mature_average(dates, ends, residuals, origins, length):
    """Average complete stock panels whose five-session labels ended before each open."""
    errors = pd.DataFrame({"origin": dates, "end": ends, "value": residuals})
    by_date = errors.groupby("origin").agg(last=("end", "max"), mean=("value", "mean"))
    ends = pd.DatetimeIndex(by_date["last"])
    if ends.hasnans or not ends.is_monotonic_increasing or ends.has_duplicates:
        raise ValueError("Labels must mature in session order")
    stop = ends.searchsorted(origins, side="left")
    if np.any(stop < length):
        raise ValueError("Insufficient mature history")
    prefix = np.r_[0., by_date["mean"].to_numpy().cumsum()]
    return (prefix[stop] - prefix[stop - length]) / length


def anchor(name):
    if name.startswith("fisher_rth_") and name != "fisher_rth_ols_level":
        return "fisher_rth_lasso"
    return {"ols_level": "raw_ols", "fisher_ols_level": "fisher_ols",
            "fisher_fixed": "fisher_lasso", "fisher_level": "fisher_lasso", "fisher_basket": "fisher_lasso",
            "rth_level": "rth_lasso", "rth_ols_level": "rth_ols",
            "fisher_rth_ols_level": "fisher_rth_ols"
            }.get(name, "predicted_fisher_z")


def fit(df, x, models):
    """Jointly fit event controls and calibrators on earlier OOS residuals only."""
    if not df[news.KEYS].equals(x[news.KEYS]):
        raise ValueError("Misaligned features")
    stocks = [name for name in models["fixed"] if name.startswith("stock_")]
    specs = {"stocks": ("stocks", stocks), "plain": ("plain", ea.UPDATED)}
    for name, cols in models.items():
        for suffix, added in POST.items():
            specs[name + suffix] = (name, cols + added)
    frames, records = [], []
    for fold in FOLDS:
        train, test = df.fold.lt(fold), df.fold.eq(fold)
        history_end = df.loc[train, "end_date"].max()
        if not train.any() or not test.any() or history_end >= df.loc[test, "forecast_date"].min():
            raise ValueError("Fold contains immature training outcomes")
        available = train | test
        out = df.loc[test, [*contract.PREDICTION_KEYS, *LABELS, "end_date"]].copy()
        out["base"] = df.loc[test, "predicted_fisher_z"]
        out[REFITS] = df.loc[test, REFITS]
        out["event"] = x.loc[test, ea.UPDATED].max(axis=1).astype(bool)
        out["day1"] = x.loc[test, "notices1"].astype(bool)
        out["peers_reporting"] = x.loc[test, "peer_count"]
        out["lag_vix"] = df.loc[test, "vix_lag1"]
        estimates = {}
        for name, (family, cols) in specs.items():
            forecast = df[anchor(family)]
            residual = df.actual_fisher_z - forecast
            matrix = x[cols].to_numpy(dtype=float)
            beta, _, rank, _ = np.linalg.lstsq(matrix[train], residual[train], rcond=None)
            if rank != len(cols):
                raise ValueError(f"Rank deficient: {name}, {fold}")
            adjusted = forecast + matrix @ beta
            estimates[name] = adjusted[test]
            if family in RAW_CHECK and name in (family, family + "_d1"):
                # Optimize the raw conditional mean separately, leaving z untouched.
                offset = (df.actual_correlation[train] - np.tanh(adjusted[train])).mean()
                estimates["rho_" + name] = (np.tanh(adjusted[test]) + offset).clip(-1, 1)
            records.append({"model": name, "fold": fold, "train_rows": int(train.sum()),
                            "last_train_label": history_end, "test_start": out.forecast_date.min(),
                            **dict(zip(cols, beta))})
            if family in ("level", "curve"):
                suffix = name[len(family):]
                for length in ROLLING:
                    shift = mature_average(df.forecast_date[available], df.end_date[available],
                                           (df.actual_fisher_z - adjusted)[available], out.forecast_date, length)
                    estimates[f"{family}_roll{length}{suffix}"] = adjusted[test] + shift
        # Half correction between identical calendar controls with and without the intercept.
        for suffix in POST:
            estimates["half" + suffix] = (estimates["fixed" + suffix] + estimates["level" + suffix]) / 2
        frames.append(pd.concat([out, pd.DataFrame(estimates, index=out.index)], axis=1))
    pred = pd.concat(frames, ignore_index=True)
    return pred, records


def validate(pred):
    if not pred.columns.is_unique:
        raise ValueError("Prediction names overlap")
    old = pd.read_parquet(prev.OUTPUT / "predictions.parquet", filters=[("target", "=", TARGET)])
    cols = [*contract.PREDICTION_KEYS, *LABELS, "base", "fixed", "plain", "level"]
    mapping = {f"{base}_notices{k}": f"{base}_d{k}" for k in (1, 2, 30) for base in ("fixed", "level")}
    cols.extend(mapping.values())
    pd.testing.assert_frame_equal(pred[cols], old.rename(columns=mapping)[cols], rtol=1e-10, atol=1e-11)
    np.testing.assert_array_equal(pred.day1, old.notice_age.eq(1))
    if len(pred) != 18150 or pred.day1.sum() != 297:
        raise ValueError("Unexpected study sample")


def main():
    from scripts import earnings_peer_analysis as analysis
    df, sessions, sources = history()
    x, models = design(df, sessions)
    pred, records = fit(df, x, models)
    validate(pred)
    common.atomic_parquet(OUTPUT / "predictions.parquet", pred)
    write("coefficients.csv", records)
    # Use the same array layout and floating-point reductions for saved-file replays.
    analysis.evaluate(pd.read_parquet(OUTPUT / "predictions.parquet"))
    common.atomic_json(ROOT / "inputs.json", {p.as_posix(): common.sha256_file(p) for p in sources})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
