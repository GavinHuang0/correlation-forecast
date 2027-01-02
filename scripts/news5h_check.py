"""Independent 5H checks on the frozen grids, news dates and paired loss ratios."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import selection_benchmark as frozen


REPORT = Path("experiments/forecast_transfer/news/relative")
LOCAL = Path("outputs/forecast_transfer/news/relative")
KEY = ["forecast_date", "sector", "stock"]
SOURCES = ("direct", "emb", "qwen", "hybrid")
REFIT = "refit_ex_spring"


def check_lags(features, sets, calendar):
    """Lag on the 501-origin exchange calendar, including dates omitted at five sessions."""
    pd.testing.assert_frame_equal(features[KEY], calendar[KEY], check_dtype=False)
    fields = sorted({c for cols in sets.values() for c in cols})
    if features.duplicated(KEY).any() or not np.isfinite(features[fields].to_numpy(float)).all():
        raise ValueError("Incomplete news inputs")
    start = features.forecast_date.drop_duplicates().iloc[64]
    valid = features.forecast_date.ge(start)
    for tag in SOURCES:
        current, lag, joint = (sets[tag + "_" + k] for k in ("combined", "lag", "joint"))
        if joint != current + lag:
            raise ValueError("Changed joint design " + tag)
        expected = features.groupby(["sector", "stock"])[current].shift(1)
        np.testing.assert_array_equal(features.loc[valid, lag].to_numpy(), expected[valid].to_numpy())
    return start


def active_start(panel, start):
    """First monthly forecast after 63 completed, eligible origins."""
    eligible = panel[panel.forecast_date.ge(start) & ~panel.protected]
    for first in panel.groupby(panel.forecast_date.dt.to_period("M")).forecast_date.min():
        if eligible.loc[eligible.end_date.lt(first), "forecast_date"].nunique() >= 63:
            return first
    raise ValueError("No active forecasts")


def loss_check(frame, stats, models, use, prefix):
    """Direct row-level SSE arithmetic independent of the evaluation bootstrap."""
    d = frame[use]
    if (stats.empty or set(stats.scale) != {"z", "rho"} or not stats.rows.eq(len(d)).all()
            or not stats.dates.eq(d.forecast_date.nunique()).all()):
        raise ValueError("Incorrect scoring sample")
    names = ["v1", *models]
    z = d[["v1", *(prefix + m for m in models)]].to_numpy(float)
    if not np.isfinite(z).all():
        raise ValueError("Missing predictions")
    for scale, pred, actual in [("z", z, d.actual_fisher_z), ("rho", np.tanh(z), d.actual_correlation)]:
        details = stats[stats.scale.eq(scale)]
        sse = pd.DataFrame((pred - actual.to_numpy()[:, None]) ** 2, columns=names, index=d.index)
        if set(details.model) != set(models) or not set(details.reference).issubset(names):
            raise ValueError("Missing model or reference")
        for col, error in [("gain", sse.sum()), *sse.groupby(d.fold).sum().iterrows()]:
            gain = 100 * (1 - details.model.map(error) / details.reference.map(error))
            np.testing.assert_allclose(details[col], gain, rtol=0, atol=1.e-8)


def check_target(target, forecasts, scores, models, start):
    ref = frozen.load(target)
    path = LOCAL.parents[1] / "selection/panel" / f"{target}.parquet"
    expected = json.loads((REPORT.parents[1] / "selection/panel.json").read_bytes())["files"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected[path.as_posix()]:
        raise ValueError("Changed outcomes for " + target)
    keys = [*frozen.KEY, "end_date", "protected"]
    pred = forecasts.loc[forecasts.target.eq(target)].sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(pred[keys], ref.sort_values(KEY)[keys].reset_index(drop=True), check_dtype=False)
    np.testing.assert_array_equal(pred.v1, ref.sort_values(KEY).benchmark_z)
    labels = pd.read_parquet(path, columns=frozen.KEY + ["end_date", "actual_fisher_z", "actual_correlation"])
    panel = pred.merge(labels, on=frozen.KEY + ["end_date"], how="left", validate="1:1")
    if not np.isfinite(panel[["actual_fisher_z", "actual_correlation"]]).all().all():
        raise ValueError("Missing outcomes")
    first = active_start(panel, start)
    active = panel.forecast_date.ge(first)
    omit = panel.forecast_date.le("2025-04-11") & panel.end_date.ge("2025-03-24")
    for prefix, skip in [("", np.zeros(len(panel), bool)), (REFIT + "__", omit)]:
        values = panel[[prefix + m for m in models]]
        if not values[skip].isna().all().all():
            raise ValueError("Unexpected prediction in omitted spring window")
        shifts = values.sub(panel.v1, axis=0)
        if (shifts.loc[~skip & (panel.protected | ~active)].ne(0).any().any()
                or shifts.loc[~skip].abs().max().max() > .100000001):
            raise ValueError("Earnings, warm-up or cap violation")
    masks = {"all": np.ones(len(panel), bool), "active": active, REFIT: ~omit,
             "after_march": panel.forecast_date.ge("2026-04-01")}
    stats = scores[scores.target.eq(target)]
    if set(stats["sample"]) != set(masks):
        raise ValueError("Unexpected sample names")
    for sample, use in masks.items():
        loss_check(panel, stats[stats["sample"].eq(sample)], models, use, REFIT + "__" if sample == REFIT else "")
    return dict(target=target, rows=len(pred), protected=int(pred.protected.sum()),
                active_from=str(first.date()), models=len(models), scores=len(stats))


def main():
    grid = frozen.load("t1_etf").sort_values(KEY).reset_index(drop=True)
    inputs = pd.read_parquet(LOCAL / "features.parquet").sort_values(KEY).reset_index(drop=True)
    sets = json.loads((LOCAL / "sets.json").read_bytes())
    start = check_lags(inputs, sets, grid)
    predictions = pd.read_parquet(LOCAL / "predictions.parquet")
    scores = pd.read_csv(REPORT / "scores.csv")
    if (set(predictions.target) != set(frozen.CHOICES) or set(scores.target) != set(frozen.CHOICES)
            or scores.duplicated(["target", "sample", "scale", "family", "model", "reference"]).any()):
        raise ValueError("Unexpected target or repeated comparison")
    checks = [check_target(t, predictions, scores, list(sets), start) for t in frozen.CHOICES]
    for entry in checks:
        print(entry)
    print("Verified", len(scores), "paired comparisons across", len(predictions), "stock-days.")
    return checks


if __name__ == "__main__":
    main()
