"""Train-only ranking of four additional stocks against six originals per sector."""
from __future__ import annotations

import numpy as np
import pandas as pd

RANK_WEIGHTS = (.875, .625, .375, .125)
DATE = "forecast_date"


def _share(x, y):
    """Return x / (x + y) for nonnegative inputs, with equal zeros at zero distance."""
    return float(x / (x + y)) if x + y else 0.


def _compare(labels, originals, additions):
    """Bound three complementary distances on the same scale, 0 (closest) to 1."""
    medians = labels.median()
    iqr = labels.quantile(.75) - labels.quantile(.25)
    center, spread = medians[originals].median(), iqr[originals].median()
    reference = labels[originals].median(axis=1).rank().to_numpy()
    reference = reference - reference.mean()
    records = []
    for ticker in additions:
        series = labels[ticker].rank().to_numpy()
        series = series - series.mean()
        norm = np.linalg.norm(series) * np.linalg.norm(reference)
        rho = float(np.clip(series @ reference / norm, -1., 1.)) if norm else 0.
        movement = (1. - rho) / 2.
        level = _share(abs(medians[ticker] - center), spread)
        scale = _share(abs(iqr[ticker] - spread), 2 * min(iqr[ticker], spread))
        records.append(dict(stock=ticker, spearman=rho, label_median=float(medians[ticker]),
            original_median=float(center), label_iqr=float(iqr[ticker]), original_iqr=float(spread),
            movement_distance=movement, level_distance=level, scale_distance=scale,
            distance=(movement + level + scale) / 3.))
    return sorted(records, key=lambda r: (r["distance"], r["stock"]))


def rules(p, spec, train_idx, original):
    """Use the purged train indices from expansion_fit.blocks, excluding validation.

    Return two mappings of training-only tickers to per-row weights and one audit
    record per addition. Both rules leave the original stocks at unit weight.
    """
    response = spec.response_column
    end = spec.target_end_column or DATE
    cols = ["sector", "stock", DATE, response] + ([end] if end != DATE else [])
    train = p.loc[train_idx, cols].copy()
    train["original"] = original.loc[train_idx]
    if (train.empty or train.drop(columns=response).isna().any().any()
            or train.duplicated(["stock",DATE]).any() or (train[end] < train[DATE]).any()
            or train[["sector","stock","original"]].drop_duplicates().stock.duplicated().any()):
        raise ValueError("Inconsistent training identities, dates or outcomes")
    weights = {"near": {}, "rank": {}}
    records = []
    for sector, group in train.groupby("sector", sort=True):
        originals = sorted(group.loc[group.original, "stock"].unique())
        additions = sorted(group.loc[~group.original, "stock"].unique())
        if len(originals) != 6 or len(additions) != 4:
            raise ValueError(f"Expected six original and four additional stocks in {sector}")
        labels = group.pivot(index=DATE, columns="stock", values=response).sort_index()
        labels = labels.loc[np.isfinite(labels.to_numpy(dtype=float)).all(axis=1)]
        if len(labels) < 2:
            raise ValueError(f"Insufficient common dates in {sector}")
        matched = group.loc[group[DATE].isin(labels.index)]
        if end != DATE and not matched.groupby(DATE)[end].nunique().eq(1).all():
            raise ValueError(f"Mismatched label horizons in {sector}")
        for rank, row in enumerate(_compare(labels, originals, additions), start=1):
            near, smooth = float(rank <= 2), RANK_WEIGHTS[rank-1]
            weights["near"][row["stock"]] = near
            weights["rank"][row["stock"]] = smooth
            records.append(dict(sector=sector, rank=rank, near_weight=near, rank_weight=smooth,
                matched_dates=len(labels), first_date=labels.index.min().date().isoformat(),
                last_date=labels.index.max().date().isoformat(),
                last_label=matched[end].max().date().isoformat(), **row))
    return weights, records
