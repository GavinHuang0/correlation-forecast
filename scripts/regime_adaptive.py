"""Reweight mature calibration residuals by recency and pre-open volatility similarity."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_components as stage2, forecast_evidence as evidence
from scripts import transfer_calibration as cal
from scripts.forecast_transfer import INDEX, OUT, ROOT, PATHS, common, csv

RESULTS = ROOT / "regimes/adaptive"
OUTPUT = OUT / "regimes/adaptive"
DECAYS = (63, 126, 252)
SIMILAR = ("vix", "realized", "both", "both_recent")
LIVE = [f"recent{k}" for k in DECAYS] + list(SIMILAR)
STALE = [m + "_stale" for m in SIMILAR]
REFERENCE = "anchor_joint"
SCALES = np.array([.25, .35])
FLOOR = .1
DELAY = 20


def market():
    """All 30 stocks move together in the weighting. Lagged features are known by 09:00."""
    sessions = cal.cal.sessions()
    dates = sessions[sessions.searchsorted(cal.START) - DELAY:]
    p = pd.read_parquet(PATHS.panel, columns=["stock", "forecast_date", "asof_session",
                                              "vix_lag1", "lagged_realized_volatility"])
    p = p[p.forecast_date.ge(dates.min())]
    groups = p.groupby("forecast_date", sort=True)
    if (not groups.size().index.equals(dates) or not groups.stock.nunique().eq(30).all()
            or not groups.size().eq(30).all() or not groups.vix_lag1.nunique().eq(1).all()
            or p.isna().any().any() or not p.asof_session.lt(p.forecast_date).all()):
        raise ValueError("Incomplete or untimely market state")
    values = groups.agg(vix=("vix_lag1", "first"), realized=("lagged_realized_volatility", "median"))
    if values.le(0).any().any() or not np.isfinite(values).all().all():
        raise ValueError("Invalid volatility measures")
    states = pd.concat([values, values.shift(DELAY).add_suffix("_stale")], axis=1)
    states["position"] = sessions.get_indexer(states.index)
    return states.loc[cal.START:]


def date_weights(train, test):
    """One vector over historical forecast dates for each prediction date."""
    age = test.position.to_numpy()[:, None] - train.position.to_numpy()[None, :]
    if (age <= 0).any():
        raise ValueError("Training dates must be strictly earlier")
    result = {"uniform": np.ones_like(age, dtype=float)}
    for k in DECAYS:
        result[f"recent{k}"] = np.exp2(-age / k)
    for suffix in ("", "_stale"):
        cols = ["vix" + suffix, "realized" + suffix]
        past = np.log(train[cols].to_numpy()) / SCALES
        query = np.log(test[cols].to_numpy()) / SCALES
        dist = (query[:, None] - past[None, :])**2
        for col, d in [("vix", dist[:, :, 0]), ("realized", dist[:, :, 1]), ("both", dist.sum(axis=2))]:
            result[col + suffix] = FLOOR + (1 - FLOOR)*np.exp(-.5*d)
        result["both_recent" + suffix] = result["both" + suffix] * result["recent126"]
    return result


def weighted_coefficients(xx, xy, w):
    """Use daily sufficient statistics to solve the weighted least-squares systems."""
    if not np.isfinite(w).all() or not (w > 0).all():
        raise ValueError("Invalid date weights")
    length, k, _ = xx.shape
    if w.shape[1] != length or xy.shape != (length, k):
        raise ValueError("Inconsistent day weights")
    normal = (w @ xx.reshape(length, -1)).reshape(-1, k, k)
    return np.linalg.solve(normal, (w @ xy)[:, :, None])[:, :, 0]


def grouped_design(df, x, anchor, fold):
    """No target from the test fold is used in the historical sufficient statistics."""
    train = df.fold.lt(fold)
    test = df.fold.eq(fold)
    if not df.end_date[train].max() < df.forecast_date[test].min():
        raise ValueError("Immature training outcomes")
    fit = x[train].reshape(-1, 30, x.shape[1])
    residual = (df.actual_fisher_z[train] - anchor[train]).to_numpy().reshape(-1, 30, 1)
    xx = fit.transpose(0, 2, 1) @ fit
    xy = (fit.transpose(0, 2, 1) @ residual)[:, :, 0]
    return train, test, xx, xy


def forecasts(target, states):
    raw = stage2.benchmark(target)
    p = cal.calibrate(target, raw, ["anchor"])
    stage2.verify_benchmark(target, p)
    df, features = cal.features(target)
    anchor = cal._align(df, raw, ["anchor"]).anchor
    cols = cal._design(cal.HORIZONS[target])[1]["joint"]
    x = features[cols].to_numpy(dtype=float)
    if not df.forecast_date.is_monotonic_increasing or not df.groupby("forecast_date").size().eq(30).all():
        raise ValueError("Need ordered complete 30-stock days")
    pieces, audit = [], []
    for fold in cal.TEST:
        train, test, xx, xy = grouped_design(df, x, anchor, fold)
        before = states.loc[df.forecast_date[train].unique()]
        now = states.loc[df.forecast_date[test].unique()]
        weights = date_weights(before, now)
        part = df.loc[test, INDEX].copy()
        part["stress"] = np.repeat(now.vix.to_numpy() >= 25, 30)
        for name, w in weights.items():
            coeff = weighted_coefficients(xx, xy, w)
            estimates = np.einsum("ijk,ik->ij", x[test].reshape(len(now), 30, -1), coeff)
            part[name] = anchor[test] + estimates.reshape(-1)
            eff = w.sum(axis=1)**2 / (w**2).sum(axis=1)
            audit.append(dict(target=target, fold=fold, model=name, train_dates=len(before), test_dates=len(now),
                              last_label=df.end_date[train].max(), first_test=now.index.min(),
                              min_effective_dates=eff.min(), median_effective_dates=np.median(eff)))
        pieces.append(part)
    fitted = pd.concat(pieces, ignore_index=True)
    if not p[INDEX].equals(fitted[INDEX]):
        raise ValueError("Changed test panel")
    replay = float((p[REFERENCE]-fitted.uniform).abs().max())
    np.testing.assert_allclose(fitted.uniform, p[REFERENCE], atol=1e-10, rtol=0)
    return pd.concat([p, fitted[["stress", *LIVE, *STALE]]], axis=1), audit, replay


def score(p):
    primary = [(m, REFERENCE) for m in LIVE]
    stale = [(m, m + "_stale") for m in SIMILAR]
    contrasts = {"adaptation": primary, "timing": stale,
                 "stale": [(m, REFERENCE) for m in STALE],
                 "interaction": [("both_recent", "both"), ("both_recent", "recent126")]}
    scores, metrics = evidence.evaluate(p, contrasts)
    subsets = evidence.breakdown(p, primary + stale)
    later, choices = evidence.select_prior(p, [REFERENCE, *LIVE])
    picked, stats = evidence.evaluate(later, {"selection": [("selected", REFERENCE)]}, sample="later")
    return pd.concat([scores, picked]), pd.concat([metrics, stats]), subsets, choices


def main():
    states = market()
    all_scores, all_metrics, subsets, selections, training, delta = [], [], [], [], [], {}
    for t in stage2.TARGETS:
        p, audit, delta[t] = forecasts(t, states)
        common.atomic_parquet(OUTPUT / f"{t}.parquet", p)
        scores, metrics, details, choices = score(p)
        all_scores.append(scores)
        all_metrics.append(metrics)
        subsets.append(details)
        selections.extend(choices)
        training.extend(audit)
    for name, data in [("scores", pd.concat(all_scores)), ("metrics", pd.concat(all_metrics)),
                       ("subsets", pd.concat(subsets)), ("selection", selections), ("training", training)]:
        csv(RESULTS / f"{name}.csv", data)
    files = [PATHS.panel, cal.cal.CAL, cal.PEER_CORE, cal.PEER_OUTPUT / "predictions.parquet",
             cal.prior.OUTPUT / "predictions.parquet", cal.prior.ROOT / "inputs.json",
             *[OUT / "transfer" / f"{t}.parquet" for t in stage2.TARGETS if t != cal.PEER]]
    common.atomic_json(RESULTS / "audit.json", dict(
        input_sha256={p.as_posix(): common.sha256_file(p) for p in files},
        log_bandwidth=SCALES.tolist(), half_lives=DECAYS, weight_floor=FLOOR, stale_sessions=DELAY,
        max_replay_error=delta))
    print(pd.concat(all_scores).query("scale == 'z' and family == 'adaptation'").pivot(
        index="model", columns="target", values="gain").round(4).to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
