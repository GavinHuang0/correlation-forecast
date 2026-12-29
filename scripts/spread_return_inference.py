"""Paired, fold-contained moving-block inference for spread-return studies."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


def _date_totals(
    predictions: pd.DataFrame, daily: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align arms before aggregating so a draw always includes the whole date."""
    models = set(predictions["model"])
    if models not in ({"A", "B"}, {"A", "B", "C"}) or set(daily["model"]) != models:
        raise ValueError("Expected matching A/B or A/B/C models")

    keys = ["fold", "forecast_date", "stock"]
    trade_keys = ["fold", "trade_date"]
    for frame, index, values in (
        (predictions, keys, ["actual_return", "predicted_return"]),
        (daily, trade_keys, ["net_return"]),
    ):
        if frame[index].isna().any().any() or not np.isfinite(
            frame[values].to_numpy(float)
        ).all():
            raise ValueError("Missing keys or nonfinite returns")
        if frame.duplicated(index + ["model"]).any():
            raise ValueError("Duplicate observations within a model")
        if frame.groupby(index[1])["fold"].nunique().gt(1).any():
            raise ValueError("Dates cannot occur in multiple folds")

    grouped = predictions.groupby(keys, observed=True)
    if grouped["actual_return"].nunique().ne(1).any():
        raise ValueError("Actual returns differ between models")
    if grouped["sector"].nunique(dropna=False).ne(1).any():
        raise ValueError("Sectors differ between models")

    forecasts = predictions.pivot(index=keys, columns="model", values="predicted_return")
    pnl = daily.pivot(index=trade_keys, columns="model", values="net_return")
    if forecasts.isna().any().any() or pnl.isna().any().any():
        raise ValueError("Unmatched observations between models")
    forecasts["zero"] = 0.0
    pnl["zero"] = 0.0
    squared = forecasts.sub(grouped["actual_return"].first(), axis=0).pow(2)
    # Sum rather than average so an unbalanced panel still estimates pooled MSE.
    losses = squared.groupby(level=["fold", "forecast_date"], observed=True).sum()
    if not losses.index.isin(pnl.index).all() or set(predictions["fold"]) != set(
        daily["fold"]
    ):
        raise ValueError("Portfolio calendar does not match forecast folds and dates")
    return losses.sort_index(), pnl.sort_index()


def _sample_totals(
    table: pd.DataFrame, block: int, resamples: int, rng: np.random.Generator
) -> pd.DataFrame:
    """Draw each fold's original number of dates, truncating only its last block."""
    totals = np.zeros((resamples, len(table.columns)))
    for _, fold in table.groupby(level="fold", observed=True):
        n = len(fold)
        if block > n:
            raise ValueError("Block length exceeds the number of dates in a fold")
        lengths = np.minimum(block, n - np.arange(0, n, block))
        starts = rng.integers(0, n - block + 1, size=(resamples, len(lengths)))
        # Prefix sums give every arm identical blocks without materializing
        # a resamples x dates x models array. No block wraps across a boundary.
        prefix = np.vstack(
            [np.zeros(len(table.columns)), fold.to_numpy(float).cumsum(axis=0)]
        )
        totals += (prefix[starts + lengths] - prefix[starts]).sum(axis=1)
    return pd.DataFrame(totals, columns=table.columns)


def compare(
    predictions: pd.DataFrame, daily: pd.DataFrame, config: dict
) -> pd.DataFrame:
    """Compare one study's forecasts and primary-cost portfolio returns.

    Positive estimates favor the candidate. Differences in net returns are
    annualized arithmetic differences, in decimal units. The trading calendar
    includes the last holding days, so it is resampled separately.
    """
    losses, pnl = _date_totals(predictions, daily)
    models = sorted(predictions["model"].unique())
    pairs = [(candidate, base) for base, candidate in combinations(models, 2)]
    pairs.extend((model, "zero") for model in models)
    settings = config["inference"]
    resamples = settings["resamples"]
    annual_factor = config["portfolio"]["annualization"] / len(pnl)
    rows = []
    for block in settings["block_sessions"]:
        if block < 1 or resamples < 1:
            raise ValueError("Block length and resamples must be positive")
        rng = np.random.default_rng([settings["seed"], block])
        for metric, table in (
            ("mse_reduction", losses),
            ("net_annualized_difference", pnl),
        ):
            draws = _sample_totals(table, block, resamples, rng)
            totals = table.sum()
            by_fold = table.groupby(level="fold", observed=True).sum()
            for candidate, base in pairs:
                if metric == "mse_reduction":
                    if totals[base] <= 0 or (draws[base] <= 0).any():
                        raise ValueError(
                            f"Undefined MSE reduction against zero loss for {base}"
                        )
                    estimate = 1 - totals[candidate] / totals[base]
                    samples = 1 - draws[candidate] / draws[base]
                    wins = by_fold[candidate] < by_fold[base]
                else:
                    estimate = (totals[candidate] - totals[base]) * annual_factor
                    samples = (draws[candidate] - draws[base]) * annual_factor
                    wins = by_fold[candidate] > by_fold[base]
                low, high = np.quantile(samples, [0.025, 0.975])
                rows.append(
                    {
                        "metric": metric,
                        "candidate": candidate,
                        "base": base,
                        "block_sessions": block,
                        "estimate": estimate,
                        "ci_low": low,
                        "ci_high": high,
                        "folds_improved": int(wins.sum()),
                        "folds_total": len(by_fold),
                    }
                )
    return pd.DataFrame(rows)
