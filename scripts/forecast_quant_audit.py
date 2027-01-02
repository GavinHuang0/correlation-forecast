"""Prequential diagnostics and fixed residual experiments for the four long-Q routes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data/features/quant/training_v2/modeling_panel.parquet"
REGISTRY = ROOT / "models/active/registry.json"
PROTOCOL = ROOT / "config/quant_training_protocol_v2.json"
RESULTS = ROOT / "experiments/forecast_review/quant"
OUTPUT = ROOT / "outputs/forecast_review/quant"
KEYS = ["forecast_date", "sector", "stock"]
ANCHOR = ["predicted_fisher_z"]
CALENDAR = ["fomc_decision_day", "scheduled_preopen_macro_count", "monday", "friday"]
GAP = ["abs_gap", "abs_etf", "pm_activity", "missing_gap", "missing_activity"]
PEERS = ["peer_gap", "sector_move", "sector_dispersion", "broad_move",
         "broad_dispersion", "missing_peer_gap"]
SIGNALS = CALENDAR + GAP + PEERS
BLOCK = 10
DRAWS = 2000
SEED = 724
PENALTY = 0.1
SHOCK = np.log1p(2)
STOCK_MODELS = ["stock_bias", "stock_centered", "stock_within_sector"]


def make_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Use only same-date market information, before filtering on available labels."""
    x = panel.sort_values(KEYS).reset_index(drop=True)
    if x.duplicated(["forecast_date", "stock"]).any():
        raise ValueError("Duplicate stock-date")
    by_sector = [x.forecast_date, x.sector]
    move = x.stock_overnight_return
    median = move.groupby(by_sector).transform("median")
    sector_mad = (move - median).abs().groupby(by_sector).transform("median")
    broad = move.groupby(x.forecast_date).transform("median")
    broad_mad = (move - broad).abs().groupby(x.forecast_date).transform("median")
    # Exclude the stock itself from the mean of the other available stocks.
    peers = move.groupby(by_sector)
    count = peers.transform("count") - move.notna().astype(int)
    peer_mean = (peers.transform("sum") - move) / count.where(count >= 2)

    def magnitude(values):
        return np.log1p(100 * values.abs())

    x["monday"] = x.forecast_date.dt.dayofweek.eq(0).astype(int)
    x["friday"] = x.forecast_date.dt.dayofweek.eq(4).astype(int)
    x["abs_gap"] = magnitude(move - x.sector_overnight_return)
    x["abs_etf"] = magnitude(x.sector_overnight_return)
    x["pm_activity"] = np.log1p(x.relative_premarket_volume_20d)
    x["missing_gap"] = x.abs_gap.isna().astype(int)
    x["missing_activity"] = x.pm_activity.isna().astype(int)
    x["peer_gap"] = magnitude(move - peer_mean)
    x["sector_move"] = magnitude(median)
    x["sector_dispersion"] = magnitude(sector_mad)
    x["broad_move"] = magnitude(broad)
    x["broad_dispersion"] = magnitude(broad_mad)
    x["missing_peer_gap"] = x.peer_gap.isna().astype(int)
    # Shift the dense, unpurged panel so the placebo does not skip T2 boundaries.
    stale = x.groupby("stock")[SIGNALS].shift(20).add_prefix("lag20_")
    return pd.concat([x, stale], axis=1)


def residual_forecast(train, test, features):
    """Minimize mean squared residual loss plus PENALTY times squared slopes."""
    fill = train[features].median().fillna(0)
    scale = StandardScaler().fit(train[features].fillna(fill))
    estimator = Ridge(alpha=PENALTY * len(train)).fit(
        scale.transform(train[features].fillna(fill)), train.error
    )
    return test.predicted_fisher_z + estimator.predict(
        scale.transform(test[features].fillna(fill))
    )


def raw_forecasts(train, test):
    """Correct inverse-transform bias with past z MSE or a past raw offset."""
    rho = np.tanh(test.predicted_fisher_z)
    taylor = rho - rho * (1 - rho**2) * train.error.pow(2).mean()
    offset = (train.actual_correlation - np.tanh(train.predicted_fisher_z)).mean()
    return taylor.clip(-1, 1), (rho + offset).clip(-1, 1)


def gap_forecast(train, test, column):
    """Only add the mean historical error for stocks crossing the 2pp threshold."""
    past = train.loc[train[column] >= SHOCK, "error"]
    shift = past.mean() if not past.empty else 0.0
    return test.predicted_fisher_z + test[column].ge(SHOCK) * shift


def add_bias_forecasts(train, test):
    """Estimate prior errors across names and a common offset for each route."""
    test["raw_taylor"], test["raw_offset"] = raw_forecasts(train, test)
    stock = test.stock.map(train.groupby("stock").error.mean())
    sector = test.sector.map(train.groupby("sector").error.mean())
    test["stock_bias"] = test.predicted_fisher_z + stock
    test["stock_centered"] = test.stock_bias - train.error.mean()
    test["stock_within_sector"] = test.stock_bias - sector
    raw_errors = train.actual_correlation - np.tanh(train.predicted_fisher_z)
    raw_stock = test.stock.map(raw_errors.groupby(train.stock).mean())
    test["raw_stock_bias"] = (np.tanh(test.predicted_fisher_z) + raw_stock).clip(-1, 1)


def prequential(x: pd.DataFrame) -> pd.DataFrame:
    experiments = {
        "affine": [],
        "calendar": CALENDAR,
        "gap": GAP,
        "breadth": PEERS,
        "combined": SIGNALS,
        "lag20": ["lag20_" + column for column in SIGNALS],
    }
    frames = []
    for fold in sorted(x.fold.unique()):
        test = x.loc[x.fold.eq(fold)].copy()
        start = test.forecast_date.min()
        if start < pd.Timestamp("2024-01-01"):
            continue
        train = x.loc[(x.forecast_date >= "2023-01-01") & (x.end_date < start)]
        if train.empty or train.forecast_date.max() >= start:
            raise ValueError("Invalid training period")
        for name, signals in experiments.items():
            test[name] = residual_forecast(train, test, ANCHOR + signals)
        add_bias_forecasts(train, test)
        test["gap_only"] = gap_forecast(train, test, "abs_gap")
        test["gap_only_lag20"] = gap_forecast(train, test, "lag20_abs_gap")
        test["combined_on_gap"] = test.combined.where(test.abs_gap >= SHOCK, test.predicted_fisher_z)
        test["train_rows"] = len(train)
        test["train_last_target_end"] = train.end_date.max()
        frames.append(test)
    return pd.concat(frames, ignore_index=True)


def earlier_check(base, target):
    """Disjoint early test dates, with at least one year of prior OOS errors."""
    frames = []
    for fold in ("fold_03", "fold_04", "fold_05", "fold_06", "fold_07", "fold_08"):
        test = base.loc[base.fold.eq(fold)].copy()
        train = base.loc[base.end_date < test.forecast_date.min()]
        add_bias_forecasts(train, test)
        frames.append(test)
    earlier = pd.concat(frames, ignore_index=True)
    return (compare(earlier, ANCHOR, target, raw=True)
            + compare(earlier, ANCHOR + STOCK_MODELS, target))


def block_totals(daily_losses: pd.DataFrame, block=BLOCK, draws=DRAWS):
    """Paired non-circular date blocks within folds, truncating the last block."""
    rng = np.random.default_rng(SEED)
    totals = np.zeros((draws, daily_losses.shape[1]))
    for _, rows in daily_losses.sort_index().groupby(level="fold"):
        n = len(rows)
        starts = rng.integers(0, n - block + 1, size=(draws, (n + block - 1) // block))
        indices = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
        totals += rows.to_numpy()[indices].sum(axis=1)
    return totals


def compare(test, models, target, *, raw=False):
    forecasts = test[models].rename(columns={"predicted_fisher_z": "active"})
    actual = test.actual_fisher_z
    if raw:
        forecasts = np.tanh(forecasts)
        forecasts["raw_taylor"] = test.raw_taylor
        forecasts["raw_offset"] = test.raw_offset
        forecasts["raw_stock_bias"] = test.raw_stock_bias
        actual = test.actual_correlation
    errors = forecasts.sub(actual, axis=0)
    if not np.isfinite(errors.to_numpy()).all():
        raise ValueError("Unmatched or non-finite forecasts")
    daily = errors.pow(2).groupby([test.fold, test.forecast_date]).sum()
    folds = daily.groupby(level="fold").sum()
    totals = block_totals(daily)
    intervals = np.percentile(100 * (1 - totals / totals[:, [0]]), [2.5, 97.5], axis=0)
    gains = 100 * (1 - folds.div(folds.active, axis=0))
    pooled = 100 * (1 - daily.sum() / daily.active.sum())
    records = []
    for i, model in enumerate(errors):
        records.append({
            "target": target, "scale": "raw" if raw else "z", "model": model,
            "rows": len(test), "dates": len(daily), "bias_pred_minus_actual": errors[model].mean(),
            "rmse": np.sqrt(errors[model].pow(2).mean()), "mae": errors[model].abs().mean(),
            "mse_gain_pct": pooled[model], "lower95": intervals[0, i],
            "upper95": intervals[1, i], "wins": int((gains[model] > 0).sum()),
            **gains[model].to_dict(),
        })
    return records


def concentration(test, target, model):
    """Attribute pooled gains and check robustness to removing each group."""
    active, actual = test.predicted_fisher_z, test.actual_fisher_z
    if model.startswith("raw_"):
        active, actual = np.tanh(active), test.actual_correlation
    ranks = active.groupby(test.forecast_date).rank()
    changed = ranks.ne(test[model].groupby(test.forecast_date).rank())
    losses = pd.DataFrame({
        "active": (active - actual).pow(2),
        "candidate": (test[model] - actual).pow(2),
    })
    totals = losses.sum()
    rows = []
    for column in ["sector", "stock"]:
        for name, group in losses.groupby(test[column]):
            part = group.sum()
            rest = totals - part
            rows.append({
                "target": target, "model": model, "group": column, "name": name, "rows": len(group),
                "rank_changes": changed.loc[group.index].sum(),
                "active_rmse": np.sqrt(part.active / len(group)),
                "candidate_rmse": np.sqrt(part.candidate / len(group)),
                "mse_gain_pct": 100 * (1 - part.candidate / part.active),
                "contribution_to_pooled_gain_pp": 100 * (part.active - part.candidate) / totals.active,
                "gain_excluding_group_pct": 100 * (1 - rest.candidate / rest.active),
            })
    return rows


def diagnostics(x, target):
    """Orthogonal projections of z errors and conditional residual summaries."""
    date = x.error.groupby(x.forecast_date).transform("mean")
    sector = x.error.groupby([x.forecast_date, x.sector]).transform("mean")
    sse = x.error.pow(2).sum()
    components = {
        "date_pct": 100 * date.pow(2).sum() / sse,
        "sector_within_date_pct": 100 * (sector - date).pow(2).sum() / sse,
        "stock_within_sector_date_pct": 100 * (x.error - sector).pow(2).sum() / sse,
    }
    groups = {
        "overall": np.ones(len(x), dtype=bool),
        "fomc": x.fomc_decision_day.eq(1),
        "other_dates": x.fomc_decision_day.eq(0),
        "gap_ge_2pct": x.abs_gap.ge(SHOCK),
        "gap_lt_2pct": x.abs_gap.lt(SHOCK),
        "gap_missing": x.abs_gap.isna(),
    }
    output = []
    for group, mask in groups.items():
        cut = x.loc[mask]
        output.append({
            "target": target, "group": group, "rows": len(cut),
            "dates": cut.forecast_date.nunique(),
            "z_bias_pred_minus_actual": -cut.error.mean(),
            "z_rmse": np.sqrt(cut.error.pow(2).mean()),
            "combined_z_rmse": np.sqrt((cut.combined - cut.actual_fisher_z).pow(2).mean()),
            "z_sse_pct": 100 * cut.error.pow(2).sum() / sse,
            **(components if group == "overall" else {}),
        })
    return output


def main():
    registry = json.loads(REGISTRY.read_text())["quantitative_models"]
    protocol = json.loads(PROTOCOL.read_text())
    ends = {f["name"]: pd.Timestamp(f["test_end"]) for f in protocol["folds"]}
    paths = {row["rung"]: ROOT / row["prediction_artifact"] for row in registry}
    data = pd.read_parquet(PANEL, columns=KEYS + [
        "stock_overnight_return", "sector_overnight_return", "relative_premarket_volume_20d",
        "target_etf_t2_end_date", "target_loo_t2_end_date", "fomc_decision_day",
        "scheduled_preopen_macro_count",
    ], filters=[("forecast_date", ">=", pd.Timestamp("2020-01-01")),
                ("forecast_date", "<=", pd.Timestamp("2026-06-30"))])
    dense = data.loc[data.forecast_date >= "2022-11-01"]
    if not dense.groupby("forecast_date").stock.nunique().eq(30).all():
        raise ValueError("Expected balanced 30-stock context panel")
    features = make_features(dense)
    results, residuals, coverage, forecasts, early, groups = [], [], [], [], [], []
    for route in registry:
        target = route["target"]
        base = pd.read_parquet(paths[route["rung"]], filters=[
            ("model", "=", route["model"]), ("target", "=", target)
        ])
        base["error"] = base.actual_fisher_z - base.predicted_fisher_z
        checks = route["evaluation"]
        if (len(base) != checks["rows"] or base.duplicated(KEYS).any()
                or base.forecast_date.max() > pd.Timestamp("2026-06-30")
                or not np.isclose(np.sqrt(base.error.pow(2).mean()),
                                  checks["fisher_z_rmse"], atol=1e-12, rtol=0)):
            raise ValueError(f"Registered route mismatch for {target}")
        for fold, part in base.groupby("fold"):
            counts = part.groupby("forecast_date").size()
            coverage.append({
                "target": target, "fold": fold, "dates": len(counts), "rows": len(part),
                "stocks_per_day_min": counts.min(), "stocks_per_day_mean": counts.mean(),
                "z_rmse": np.sqrt(part.error.pow(2).mean()),
            })
        if target.startswith("t2"):
            end_col = f"target_{target[-3:]}_t2_end_date"
            base = base.merge(data[KEYS + [end_col]].rename(columns={end_col: "end_date"}),
                              on=KEYS, how="left", validate="1:1")
        else:
            base["end_date"] = base.forecast_date
        if not base.end_date.between(base.forecast_date, base.fold.map(ends)).all():
            raise ValueError(f"Target crosses boundary for {target}")
        early.extend(earlier_check(base, target))
        x = base.loc[base.forecast_date >= "2023-01-01"].merge(
            features, how="left", on=KEYS, validate="1:1"
        )
        if x.lag20_monday.isna().any() or not x.groupby("forecast_date").size().eq(30).all():
            raise ValueError("Missing or unbalanced inputs")
        models = ANCHOR + ["affine", "calendar", "gap", "breadth", "combined", "lag20"]
        models += ["combined_on_gap", "gap_only", "gap_only_lag20"]
        models += STOCK_MODELS
        if target.startswith("t2"):
            tree = pd.read_parquet(paths["rung_03"], filters=[
                ("target", "=", target), ("model", "=", "xgboost")
            ]).rename(columns={"predicted_fisher_z": "xgboost"})
            x = x.merge(tree[KEYS + ["fold", "actual_fisher_z", "xgboost"]],
                        on=KEYS + ["fold", "actual_fisher_z"], how="left", validate="1:1")
            models.append("xgboost")
        test = prequential(x)
        for raw in (False, True):
            results.extend(compare(test, models, target, raw=raw))
        for model in ["raw_taylor", "raw_stock_bias", "stock_centered", "stock_within_sector"]:
            groups.extend(concentration(test, target, model))
        residuals.extend(diagnostics(test, target))
        forecasts.append(test[KEYS + ["fold", "target", "end_date", "train_last_target_end",
                                      "train_rows", "actual_fisher_z", "actual_correlation",
                                      "raw_taylor", "raw_offset", "raw_stock_bias"] + models])
    RESULTS.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.concat(forecasts, ignore_index=True).to_parquet(OUTPUT / "predictions.parquet", index=False)
    for name, rows in [("comparisons", results), ("diagnostics", residuals),
                       ("coverage", coverage), ("earlier", early), ("groups", groups)]:
        pd.DataFrame(rows).to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.8f")
    digest = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [REGISTRY, PROTOCOL, PANEL, *paths.values()]}
    (RESULTS / "inputs.json").write_text(json.dumps(digest, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(results).query(
        "scale == 'z' or model in ['raw_taylor', 'raw_offset', 'raw_stock_bias']"
    ).iloc[:, :12].to_string(index=False))


if __name__ == "__main__":
    main()
