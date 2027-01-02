"""Hold calendar coefficients at the long-history fit while adapting stock and sector levels."""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import regime_adaptive as adapt, transfer_calibration as cal
from scripts.forecast_transfer import INDEX, OUT, ROOT, common

RESULTS = ROOT / "protected/coefficients"
OUTPUT = OUT / "protected/coefficients"
RULES = ("recent126", "recent252", "both_recent")
POST = {1: "notices2", 5: "notices1"}


def protected_mask(cols, horizon):
    """Protect the three calendar terms, reporting-peer count and horizon-specific post effect."""
    post = POST[horizon]
    protected = {*cal.ea.UPDATED, "peer_count", post}
    if len(set(cols)) != len(cols) or not protected.issubset(cols):
        raise ValueError("Incomplete or duplicated calendar controls")
    for col in set(cols) - protected:
        if not (col.startswith(("stock_", "sector_")) or col == "constant"):
            raise ValueError(f"Unclassified calibration term {col}")
    return np.array([c in protected for c in cols])


def constrained_fit(xx, xy, weights, base, locked):
    """Refit free slopes to residuals after subtracting the fixed contribution."""
    if locked.shape != (xx.shape[1],) or locked.dtype != bool or not locked.any() or locked.all():
        raise ValueError("Invalid protected column mask")
    free_xx = xx[:, ~locked, :][:, :, ~locked]
    free_xy = xy[:, ~locked] - xx[:, ~locked, :][:, :, locked] @ base[locked]
    beta = np.broadcast_to(base, (len(weights), len(base))).copy()
    beta[:, ~locked] = adapt.weighted_coefficients(free_xx, free_xy, weights)
    return beta


def decompose(x, coeff_delta, locked, cols, frozen, adaptive, truth):
    """Attribute the exact held-out SSE gap, splitting interactions equally."""
    exposure = x * coeff_delta[:, None, :]
    delta = exposure.reshape(-1, len(cols))
    changes = pd.DataFrame(delta[:, locked], columns=np.array(cols)[locked])
    changes["levels"] = delta[:, ~locked].sum(axis=1)
    np.testing.assert_allclose(changes.sum(axis=1), adaptive - frozen, atol=1e-11, rtol=0)
    effect = changes.mul(adaptive + frozen - 2 * truth, axis=0)
    np.testing.assert_allclose(effect.sum(axis=1), (adaptive - truth)**2 - (frozen - truth)**2,
                               atol=1e-11, rtol=0)
    return effect


def frozen_predictions(target, states, *, diagnostics=None):
    """Return keyed Fisher z forecasts on the same panel as the archived adaptive fits."""
    horizon = cal.HORIZONS[target]
    df, features = cal.features(target)
    if not df.forecast_date.is_monotonic_increasing or not df.groupby("forecast_date").size().eq(30).all():
        raise ValueError("Need ordered complete 30-stock days")
    archive = pd.read_parquet(adapt.OUTPUT / f"{target}.parquet")
    test_rows = df[df.fold.isin(cal.TEST)].reset_index(drop=True)
    if not test_rows[INDEX].equals(archive[INDEX]) or not archive.target.eq(target).all():
        raise ValueError("Archived keys differ")
    np.testing.assert_allclose(test_rows[cal.LABELS], archive[cal.LABELS], atol=1e-11, rtol=0)
    anchor = cal._align(df, adapt.stage2.benchmark(target), ["anchor"]).anchor
    cols = cal._design(horizon)[1]["joint"]
    locked = protected_mask(cols, horizon)
    x = features[cols].to_numpy(dtype=float)
    chunks = []
    for fold in cal.TEST:
        train, test, xx, xy = adapt.grouped_design(df, x, anchor, fold)
        early = states.loc[df.forecast_date[train].unique()]
        now = states.loc[df.forecast_date[test].unique()]
        weights = adapt.date_weights(early, now)
        previous = archive[archive.fold.eq(fold)]
        part = df.loc[test, INDEX].copy()
        raw = anchor[test].to_numpy()
        np.testing.assert_allclose(raw, previous.anchor, atol=1e-11, rtol=0)
        base = np.linalg.solve(xx.sum(axis=0), xy.sum(axis=0))
        uniform = raw + x[test] @ base
        np.testing.assert_allclose(uniform, previous[adapt.REFERENCE], atol=1e-10, rtol=0)
        current_x = x[test].reshape(len(now), 30, -1)
        for rule in RULES:
            full = adapt.weighted_coefficients(xx, xy, weights[rule])
            beta = constrained_fit(xx, xy, weights[rule], base, locked)
            adaptive = raw + np.einsum("ijk,ik->ij", current_x, full).ravel()
            np.testing.assert_allclose(adaptive, previous[rule], atol=1e-10, rtol=0)
            frozen = raw + np.einsum("ijk,ik->ij", current_x, beta).ravel()
            part["freeze_" + rule] = frozen
            if diagnostics is None:
                continue
            meta = dict(target=target, fold=fold, rule=rule)
            diagnostics["training"].append(dict(
                **meta, train=len(df[train]), test=len(part), last_label=df.end_date[train].max(),
                first_test=now.index.min(), uniform_error=np.max(abs(uniform - previous[adapt.REFERENCE])),
                adaptive_error=np.max(abs(adaptive - previous[rule])),
                frozen_drift=np.max(abs(beta[:, locked] - base[locked]))))
            for j in np.flatnonzero(locked):
                diagnostics["coefficients"].append(dict(
                    **meta, term=cols[j], train_nonzero=int(np.count_nonzero(x[train, j])),
                    test_nonzero=int(np.count_nonzero(x[test, j])), uniform=base[j],
                    adaptive_mean=full[:, j].mean(), adaptive_min=full[:, j].min(),
                    adaptive_max=full[:, j].max(), mean_abs_shift=np.mean(abs(full[:, j] - base[j]))))
            # Outcomes from this fold appear only in the diagnostic comparison below.
            truth = previous.actual_fisher_z.to_numpy()
            details = decompose(current_x, full - beta, locked, cols, frozen, adaptive, truth)
            event = features.event[test].to_numpy()
            post = features[POST[horizon]][test].to_numpy(dtype=bool)
            groups = {"event": event, "post_only": post & ~event, "other": ~(event | post)}
            for group, mask in groups.items():
                losses = {k + "_sse": np.sum((v[mask] - truth[mask])**2)
                          for k, v in [("uniform", uniform), ("adaptive", adaptive), ("frozen", frozen)]}
                effects = details.loc[mask].sum().rename({"notices1": "post", "notices2": "post"})
                diagnostics["decomposition"].append(dict(
                    **meta, group=group, rows=mask.sum(), **losses, **effects.to_dict()))
        chunks.append(part)
    out = pd.concat(chunks, ignore_index=True)
    if not out[INDEX].equals(archive[INDEX]) or not np.isfinite(out.drop(columns=INDEX)).all().all():
        raise ValueError("Unmatched or incomplete frozen predictions")
    return out


def main():
    states = adapt.market()
    diagnostics = {name: [] for name in ("training", "coefficients", "decomposition")}
    inputs = [adapt.RESULTS / "audit.json", cal.prior.ROOT / "inputs.json", cal.PEER_CORE,
              adapt.PATHS.panel, cal.cal.CAL]
    outputs = []
    for target in adapt.stage2.TARGETS:
        predictions = frozen_predictions(target, states, diagnostics=diagnostics)
        path = OUTPUT / f"{target}.parquet"
        common.atomic_parquet(path, predictions)
        outputs.append(path)
        inputs.append(adapt.OUTPUT / f"{target}.parquet")
        if target != cal.PEER:
            inputs.append(OUT / "transfer" / f"{target}.parquet")
        print(target, len(predictions), flush=True)
    for name, rows in diagnostics.items():
        common.atomic_text(RESULTS / (name + ".csv"), pd.DataFrame(rows).to_csv(
            index=False, lineterminator="\n", float_format="%.15g"))
    common.atomic_json(RESULTS / "audit.json", {
        "inputs": {p.as_posix(): common.sha256_file(p) for p in inputs},
        "forecasts": {p.as_posix(): common.sha256_file(p) for p in outputs}})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
