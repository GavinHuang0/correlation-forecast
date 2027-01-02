"""Lagged regular-session component means for direct and component comparisons."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from scripts import transfer_history as history
from scripts.transfer_history import BENCHMARKS, DENSE, KEYS, LENGTHS, PANEL, common, price, target

ROOT = Path("experiments/forecast_transfer/components/history")
OUTPUT = Path("outputs/forecast_transfer/components/history.parquet")
PARTS = ("cov", "var", "ref")


def names(benchmark, length):
    return [f"{benchmark}_{part}{length}" for part in PARTS]


def source(benchmark, horizon):
    return [f"target_{benchmark}_t{horizon}_{part}" for part in target.COMPONENTS]


def build(daily, sessions):
    """Shift on exchange dates before aggregating. Never use the origin's realized values."""
    if not sessions.is_monotonic_increasing or not sessions.is_unique:
        raise ValueError("Expected ordered exchange sessions")
    if daily.duplicated(["stock", "forecast_date"]).any() or not daily.forecast_date.isin(sessions).all():
        raise ValueError("Invalid daily components")
    frames = []
    for stock, rows in daily.groupby("stock"):
        if rows.sector.nunique() != 1:
            raise ValueError("Ambiguous stock sector")
        x = rows.set_index("forecast_date").reindex(sessions)
        out = {"forecast_date": sessions, "stock": stock, "sector": rows.sector.iloc[0]}
        for b in BENCHMARKS:
            lagged = x[source(b, 1)].shift(1)
            for n in LENGTHS:
                values = lagged.rolling(n, min_periods=n).mean()
                out.update(dict(zip(names(b, n), values.to_numpy().T, strict=True)))
        frames.append(pd.DataFrame(out))
    return pd.concat(frames, ignore_index=True)


def compare(components, reference):
    """Verify reconstruction and missingness on raw correlations, prior to clipping."""
    cov, var, ref = components.to_numpy().T
    has_data = np.isfinite(components).all(axis=1)
    if (var[has_data] <= 0).any() or (ref[has_data] <= 0).any():
        raise ValueError("Nonpositive variance")
    recomputed = cov / np.sqrt(var * ref)
    np.testing.assert_allclose(recomputed, reference, equal_nan=True, atol=1e-10, rtol=0.)
    return {"valid": int(reference.count()), "missing": int(reference.isna().sum()),
            "max_abs_diff": float(np.nanmax(np.abs(recomputed - reference)))}


def audit(panel, result, prior, sessions):
    if not result[KEYS].equals(panel[KEYS]) or not prior[KEYS].equals(panel[KEYS]):
        raise ValueError("Panel keys differ")
    pos = sessions.get_indexer(panel.forecast_date)
    if (pos <= 0).any() or not (panel.asof_session == sessions[pos - 1]).all():
        raise ValueError("Wrong as-of session")
    labels, overlaps = {}, {}
    for b in BENCHMARKS:
        for horizon in (1, 2):
            label = f"target_{b}_t{horizon}_correlation"
            labels[label] = compare(panel[source(b, horizon)], panel[label])
        for n in LENGTHS:
            name = f"{b}_r{n}"
            overlaps[name] = compare(result[names(b, n)], prior[name])
    x = result.drop(columns=KEYS)
    if np.isinf(x.to_numpy()).any() or x.isna().all().any():
        raise ValueError("Missing or non-finite feature")
    recent = result.forecast_date.ge("2024-01-01")
    return dict(rows=len(result), features=x.shape[1], study_rows=int(recent.sum()),
                full_missing=x.isna().sum().to_dict(), study_missing=x[recent].isna().sum().to_dict(),
                label_reconstruction=labels, lag_reconstruction=overlaps)


def main():
    calendar = target.DEFAULT_CALENDAR
    sessions = price.load_official_sessions(calendar)
    daily = pd.read_parquet(DENSE, columns=KEYS + [c for b in BENCHMARKS for c in source(b, 1)])
    panel = pd.read_parquet(PANEL, columns=KEYS + ["asof_session"] +
                            [c for b in BENCHMARKS for h in (1, 2)
                             for c in [*source(b, h), f"target_{b}_t{h}_correlation"]])
    prior = pd.read_parquet(history.OUTPUT, columns=KEYS + [
        col for b in BENCHMARKS for col in history.rth_names(b)])
    result = panel[KEYS].merge(build(daily, sessions), on=KEYS, how="left", validate="one_to_one")
    checks = audit(panel, result, prior, sessions)
    common.atomic_parquet(OUTPUT, result)
    checks["sha256"] = {path.as_posix(): price.sha256_file(path)
                        for path in (calendar, PANEL, DENSE, history.OUTPUT, OUTPUT)}
    common.atomic_json(ROOT / "audit.json", checks)
    print(OUTPUT, checks["rows"], checks["features"], sum(checks["study_missing"].values()))
    print(checks["label_reconstruction"], checks["lag_reconstruction"])


if __name__ == "__main__":
    main()
