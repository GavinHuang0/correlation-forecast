"""Paired random sector controls using only entry dates and available sectors."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _blocks(pairs: pd.DataFrame, n_paths: int) -> list[np.ndarray]:
    """Return date-by-sector arrays of original row positions in canonical order."""
    if not isinstance(n_paths, (int, np.integer)) or n_paths < 1:
        raise ValueError("Expected at least one random path")
    keys = ["fold", "forecast_date", "sector"]
    frame = pairs[keys].reset_index(drop=True)
    if frame.empty or frame.isna().any().any():
        raise ValueError("Missing sector keys")
    if frame.duplicated(["forecast_date", "sector"]).any():
        raise ValueError("Duplicate sector on an entry date")
    if frame.groupby("forecast_date", observed=True).fold.nunique().gt(1).any():
        raise ValueError("An entry date cannot belong to multiple folds")

    groups = {}
    ordered = frame.sort_values(keys)
    for (fold, _), day in ordered.groupby(keys[:2], sort=False, observed=True):
        universe = tuple(day.sector)
        groups.setdefault((fold, universe), []).append(day.index.to_numpy())
    return [np.stack(rows) for rows in groups.values()]


def uniform_ranks(pairs: pd.DataFrame, n_paths: int, seed: int) -> np.ndarray:
    """Independently permute ranks 1..N on each date and path, aligned to pairs.

    Reusing the seed across models pairs the draws. Thresholding the same
    ranks at multiple values of k gives nested samples without replacement.
    """
    blocks = _blocks(pairs, n_paths)
    rng = np.random.default_rng(seed)
    ranks = np.empty((n_paths, len(pairs)), dtype=np.int32)
    for rows in blocks:
        labels = np.arange(1, rows.shape[1] + 1, dtype=ranks.dtype)
        ranks[:, rows] = rng.permuted(np.broadcast_to(labels, (n_paths, *rows.shape)), axis=2)
    return ranks


def shuffled_sets(pairs: pd.DataFrame, selected, n_paths: int, seed: int) -> np.ndarray:
    """Shuffle complete selected subsets across dates in each fold and universe.

    This preserves sector counts and co-occurrence. With a fixed top-k rule
    the daily number of trades is also unchanged. The control is retrospective.
    """
    selected = np.asarray(selected)
    if selected.shape != (len(pairs),) or selected.dtype != np.bool_:
        raise ValueError("Expected one boolean selection per pair in row order")
    blocks = _blocks(pairs, n_paths)
    rng = np.random.default_rng(seed)
    masks = np.empty((n_paths, len(pairs)), dtype=bool)
    for rows in blocks:
        dates = np.broadcast_to(np.arange(len(rows)), (n_paths, len(rows)))
        masks[:, rows] = selected[rows][rng.permuted(dates, axis=1)]
    return masks
