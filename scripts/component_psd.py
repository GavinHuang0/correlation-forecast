"""Paired direct z and log-covariance-matrix forecasts on v2 outer folds."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts import transfer_history as history
from scripts.correlation_training import training_common as core
from scripts.quant_deterministic_news_training_v4 import common

ROOT = Path("experiments/forecast_transfer/components/psd")
OUTPUT = Path("outputs/forecast_transfer/components/psd")
PROTOCOL = Path("config/quant_training_protocol_v2.json")
KEYS = ["forecast_date", "sector", "stock"]
RISK = ["lagged_realized_volatility", "sector_lagged_realized_volatility",
        "lagged_sector_return_dispersion", "vix_lag1"]
GRID = (1e-5, 1e-4, .001, .01, .1, 1.)
OUTCOMES = ["actual_fisher_z", "actual_correlation"]
MODELS = ["logmatrix", "logdirect"]


def unpack(values):
    """Column order is stock variance, covariance, benchmark variance."""
    return np.asarray(values, dtype=float)[:, [0, 1, 1, 2]].reshape(-1, 2, 2)


def symmetric_map(values, transform):
    matrix = unpack(values)
    if not np.isfinite(matrix).all():
        raise ValueError("Missing or infinite entries")
    eig, vectors = np.linalg.eigh(matrix)
    if transform is np.log and (eig <= 0).any():
        raise ValueError("Realized matrix must be positive definite")
    transformed = (vectors * transform(eig)[:, None, :]) @ vectors.transpose(0, 2, 1)
    return transformed[:, [0, 0, 1], [0, 1, 1]]


def recover(log_entries):
    entries = symmetric_map(log_entries, np.exp)
    variance, covariance, reference = entries.T
    smallest = np.linalg.eigvalsh(unpack(entries))[:, 0]
    if not np.isfinite(entries).all() or (smallest <= 0).any():
        raise ValueError("Invalid matrix exponential")
    rho = covariance / np.sqrt(variance * reference)
    if not np.isfinite(rho).all() or np.any(np.abs(rho) >= 1):
        raise ValueError("Out-of-range reconstructed correlation")
    return rho, smallest


def labels(panel, spec):
    prefix = f"target_{spec.benchmark}_{spec.horizon}_"
    components = [prefix + c for c in ("stock_realized_variance", "realized_covariance",
                                        "benchmark_realized_variance")]
    available = panel[spec.response_column].notna()
    entries = panel.loc[available, components].to_numpy()
    log_entries = symmetric_map(entries, np.log)
    rho, _ = recover(log_entries)
    actual = panel.loc[available, spec.correlation_column].to_numpy()
    actual_z = panel.loc[available, spec.response_column].to_numpy()
    np.testing.assert_allclose(rho, actual, atol=1e-12, rtol=0)
    np.testing.assert_allclose(core.correlation_to_fisher(rho), actual_z, atol=1e-12, rtol=0)
    outputs = np.full((len(panel), 4), np.nan)
    outputs[available] = np.column_stack([log_entries, actual_z])
    return outputs, float(np.max(np.abs(rho - actual)))


def predictors(panel, spec):
    corr = [*spec.core_features, *history.rth_names(spec.benchmark)]
    core.validate_feature_columns([*corr, *RISK])
    if panel[corr].abs().gt(1.00000001).any().any() or panel[RISK].lt(0).any().any():
        raise ValueError("Unexpected input range")
    x = pd.DataFrame(core.correlation_to_fisher(panel[corr]), columns=corr, index=panel.index)
    x[RISK] = np.log1p(panel[RISK])
    return x


def prepare(x, train, test):
    impute = SimpleImputer(strategy="median", keep_empty_features=True)
    a = impute.fit_transform(x.iloc[train])
    b = impute.transform(x.iloc[test])
    scale = StandardScaler().fit(a)
    return scale.transform(a), scale.transform(b)


def partition(panel, spec, fold):
    masks = core.split_masks(panel, spec, fold)
    train, valid, test = (np.flatnonzero(masks[k]) for k in ("train", "validation", "test"))
    ends = panel[spec.target_end_column or "forecast_date"]
    if not (ends.iloc[train].max() < panel.forecast_date.iloc[valid].min() and
            ends.iloc[valid].max() < panel.forecast_date.iloc[test].min()):
        raise ValueError("Immature outcomes in train or validation")
    return train, valid, test


def predict(train, response, test, lam):
    # Independent regressions for all right-hand sides, no cross-output regularization.
    return Ridge(alpha=lam * len(train), solver="cholesky").fit(train, response).predict(test)


def fit_fold(x, y, train, valid, test):
    a, b = prepare(x, train, valid)
    losses = []
    for penalty in GRID:
        estimate = predict(a, y[train], b, penalty)
        rho, _ = recover(estimate[:, :3])
        pairs = np.column_stack([core.correlation_to_fisher(rho), estimate[:, 3]])
        losses.append(np.square(pairs - y[valid, 3:]).mean(axis=0))
    chosen = np.argmin(losses, axis=0)
    lm, direct = (GRID[i] for i in chosen)
    fit = np.r_[train, valid]
    a, b = prepare(x, fit, test)
    log_entries = predict(a, y[fit, :3], b, lm)
    rho, min_eig = recover(log_entries)
    preds = np.column_stack([core.correlation_to_fisher(rho), predict(a, y[fit, 3], b, direct)])
    stats = dict(matrix_lambda=lm, direct_lambda=direct, min_prediction_eigenvalue=min_eig.min(),
                 max_abs_rho=np.abs(rho).max(), clipped=int((np.abs(rho) > .995).sum()),
                 matrix_validation_mse=losses[chosen[0]][0], direct_validation_mse=losses[chosen[1]][1])
    return preds, stats


def forecasts(panel, spec, protocol):
    x = predictors(panel, spec)
    y, replay_error = labels(panel, spec)
    outputs, audit = [], []
    for fold in protocol["folds"]:
        name = fold["name"]
        if name < "fold_03":
            continue
        tr, va, te = partition(panel, spec, fold)
        predicted, stats = fit_fold(x, y, tr, va, te)
        frame = panel.iloc[te][[*KEYS, spec.response_column, spec.correlation_column]].rename(
            columns={spec.response_column: OUTCOMES[0], spec.correlation_column: OUTCOMES[1]})
        frame["fold"] = name
        frame["target"] = spec.name
        frame[MODELS] = predicted
        outputs.append(frame)
        ends = panel[spec.target_end_column or "forecast_date"]
        audit.append(dict(target=spec.name, fold=name, train=len(tr), validation=len(va), test=len(te),
                          train_end=ends.iloc[tr].max(), first_validation=panel.forecast_date.iloc[va].min(),
                          validation_end=ends.iloc[va].max(), first_test=panel.forecast_date.iloc[te].min(),
                          **stats))
    result = pd.concat(outputs, ignore_index=True)
    if result.duplicated(KEYS).any() or not np.isfinite(result[MODELS + OUTCOMES]).all().all():
        raise ValueError("Missing or duplicate model estimates")
    return result, audit, dict(features=x.columns.tolist(), max_abs_roundtrip_error=replay_error)


def main():
    protocol = core.load_protocol(PROTOCOL)
    path = core.resolve_training_paths(protocol).panel
    panel = core.load_panel(path)
    core.validate_panel_information_set(panel)
    prior = common.load_json(history.ROOT / "audit.json")["sha256"]
    for source in (path, history.OUTPUT):
        if common.sha256_file(source) != prior[source.as_posix()]:
            raise ValueError(f"Changed history source {source}")
    features = pd.read_parquet(history.OUTPUT)
    panel = panel.merge(features, on=KEYS, how="left", validate="1:1", indicator=True)
    if not panel._merge.eq("both").all() or len(panel) != len(features):
        raise ValueError("Misaligned history")
    inputs = {p.as_posix(): common.sha256_file(p) for p in [PROTOCOL, path, history.OUTPUT]}
    info = dict(inputs=inputs, lambda_grid=GRID, targets={})
    fits = []
    for spec in core.target_specs():
        pred, rows, meta = forecasts(panel, spec, protocol)
        common.atomic_parquet(OUTPUT / f"{spec.name}.parquet", pred)
        fits.extend(rows)
        info["targets"][spec.name] = meta
        print(spec.name, len(pred), meta["max_abs_roundtrip_error"], flush=True)
    common.atomic_text(ROOT / "training.csv", pd.DataFrame(fits).to_csv(index=False, lineterminator="\n"))
    common.atomic_json(ROOT / "audit.json", info)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
