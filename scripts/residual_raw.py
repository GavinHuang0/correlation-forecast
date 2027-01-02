"""Supplement held-out Fisher forecasts with a raw conditional-mean candidate."""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import protected_calibration as study
from scripts.forecast_evidence import weights
from scripts.forecast_transfer import INDEX, LABELS, common, csv

ROOT = study.RESULTS.parent / "residuals/raw"
OUTPUT = study.OUTPUT.parent / "residuals/raw"
MODELS = ("raw", "offset", "curvature", "smear")


def raw_candidates(z, errors, offset, protected):
    """Apply a single set of prior-only corrections to the next forecast half."""
    z = np.asarray(z, dtype=float)
    errors = np.asarray(errors, dtype=float)
    protected = np.asarray(protected, dtype=bool)
    if z.shape != protected.shape or not len(errors) or not np.isfinite(errors).all():
        raise ValueError("Expected matched forecasts and complete residuals")
    raw = np.tanh(z)
    out = dict(raw=raw, offset=np.clip(raw+offset, -1, 1),
               curvature=np.clip(raw-raw*(1-raw**2)*np.mean(errors**2), -1, 1))
    # Integrate the inverse transform against the full empirical residual distribution.
    smear = raw.copy()
    usable = np.flatnonzero(~protected)
    for start in range(0, len(usable), 128):
        ix = usable[start:start+128]
        smear[ix] = np.tanh(z[ix, None]+errors[None, :]).mean(axis=1)
    out["smear"] = smear
    for values in out.values():
        values[protected] = raw[protected]
    return out


def predict(p):
    if tuple(p.fold.unique()) != study.cal.TEST or p.duplicated(INDEX).any():
        raise ValueError("Unmatched calibration sample")
    rows, audit = [], []
    for fold in study.cal.TEST[1:]:
        fit = p.loc[p.fold.lt(fold) & ~p.extended]
        test = p.loc[p.fold.eq(fold)].copy()
        if fit.empty or fit.end_date.max() >= test.forecast_date.min():
            raise ValueError("Immature labels or missing history")
        error = (fit.actual_fisher_z-fit.baseline).to_numpy()
        shift = (fit.actual_correlation-np.tanh(fit.baseline)).mean()
        for name, values in raw_candidates(test.baseline, error, shift, test.extended).items():
            test[name] = values
        for name in MODELS:
            if not test[name].between(-1.,1.).all() or not test[name][test.extended].equals(test.raw[test.extended]):
                raise ValueError("Invalid conditional means or disturbed protected rows")
        audit.append(dict(target=test.target.iloc[0], fold=fold, train=len(fit), test=len(test),
                          protected=test.extended.sum(), last_label=fit.end_date.max(),
                          first_test=test.forecast_date.min(), prior_shift=shift,
                          z_residual_mean=error.mean(), z_mse=(error**2).mean()))
        rows.append(test)
    return pd.concat(rows, ignore_index=True), audit


def score(p):
    errors = p[list(MODELS)].sub(p.actual_correlation, axis=0)
    sizes = tuple(p.groupby("fold").forecast_date.nunique())
    rows = []
    cases = [(name, "raw") for name in MODELS[1:]] + [("curvature","offset"), ("smear","curvature")]
    for sample, keep in [("all", np.ones(len(p), bool)), ("unprotected", ~p.extended)]:
        # Keep dates without eligible rows on the original grid.
        daily = errors.pow(2).mul(np.asarray(keep), axis=0).groupby([p.fold, p.forecast_date]).sum()
        sums = daily.sum()
        folds = daily.groupby(level=0).sum()
        boot = pd.DataFrame(weights(sizes) @ daily.to_numpy(), columns=MODELS)
        for name, ref in cases:
            delta = 100*(1-folds[name]/folds[ref])
            lo, hi = np.quantile(100*(1-boot[name]/boot[ref]), [.025,.975])
            mse = sums/np.sum(keep)
            rows.append(dict(target=p.target.iloc[0], sample=sample, model=name, reference=ref,
                             rows=np.sum(keep), dates=sum(sizes), gain=100*(1-sums[name]/sums[ref]),
                             lo=lo, hi=hi, wins=(delta > 0).sum(),
                             bias=errors[name][keep].mean(), ref_bias=errors[ref][keep].mean(),
                             rmse=np.sqrt(mse[name]), ref_rmse=np.sqrt(mse[ref]),
                             mae=errors[name][keep].abs().mean(), ref_mae=errors[ref][keep].abs().mean(),
                             **delta.to_dict()))
    return rows


def main():
    hashes = common.load_json(study.RESULTS/"audit.json")["output_sha256"]
    scores, audit = [], []
    for target in study.TARGETS:
        path = study.OUTPUT/f"{target}.parquet"
        if common.sha256_file(path) != hashes[path.as_posix()]:
            raise ValueError("Input forecast mismatch")
        baseline = "extended_"+study.primary(target) if target.endswith("etf") else study.BASE
        p = pd.read_parquet(path, columns=[*INDEX, "target", *LABELS, "end_date", "extended", baseline])
        p = p.rename(columns={baseline:"baseline"})
        out, records = predict(p)
        np.testing.assert_array_equal(p.loc[p.fold.ne(study.cal.TEST[0]),"baseline"], out.baseline)
        common.atomic_parquet(OUTPUT/f"{target}.parquet", out)
        scores.extend(score(out))
        audit.extend(records)
    csv(ROOT/"training.csv", audit)
    csv(ROOT/"scores.csv", scores)
    print(pd.DataFrame(scores).query("sample=='all'").round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
