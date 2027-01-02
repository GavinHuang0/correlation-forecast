"""Experiment 2. Forecast regular-session variance, reference variance and covariance."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.forecast_transfer import (CONF, INDEX, KEYS, LABELS, OUT, ROOT, common, core, csv,
                                       frame, hist, load, matrices, partitions, rung)
from scripts import forecast_evidence as evidence

STAGE = "components"
DATA = OUT / STAGE
RESULTS = ROOT / STAGE
METHODS = ["tree", "ridge", "arith", "logmatrix"]
DIRECT = {"tree":"direct_tree", "ridge":"direct_ridge", "arith":"direct_ridge", "logmatrix":"logdirect"}
TARGETS = ("t2_etf", "t2_loo", "t1_etf", "t1_loo")
FIELDS = ("realized_covariance", "stock_realized_variance", "benchmark_realized_variance")


def benchmark(t):
    """Strong transfer reference. All raw forecasts supplied out-of-sample, pre-calendar."""
    if t == "t2_loo":
        d, _ = evidence.cal.features(t)
        return d[[*INDEX, *LABELS, "fisher_rth_lasso"]].rename(columns={"fisher_rth_lasso":"anchor"})
    col = "brief_mix" if t.startswith("t1") else "brief_lasso"
    return pd.read_parquet(OUT/"transfer"/f"{t}.parquet", columns=[*INDEX, *LABELS, col]).rename(columns={col:"anchor"})


def verify_benchmark(t, p):
    if t == "t2_loo":
        np.testing.assert_allclose(p.anchor_joint, p.prior, atol=1e-10, rtol=0)
    else:
        ref = "brief_mix_joint" if t.startswith("t1") else "brief_lasso_joint"
        q = pd.read_parquet(OUT/"transfer"/f"{t}_scored.parquet", columns=[*INDEX, ref])
        if not p[INDEX].equals(q[INDEX]):
            raise ValueError("Transfer keys changed")
        np.testing.assert_allclose(p.anchor_joint, q[ref], atol=1e-10, rtol=0)


def prepare(panel, spec):
    matrix, cols, _ = matrices(panel, spec)["both"]
    prefix = spec.benchmark
    # Append past log variances to the transformed correlation predictors.
    added = {}
    for k in hist.LENGTHS:
        for part in ["var", "ref"]:
            v = panel[f"{prefix}_{part}{k}"]
            if v.dropna().le(0).any():
                raise ValueError("Nonpositive historical variance")
            added[f"log_{part}{k}"] = np.log(v)
    matrix = pd.concat([matrix, pd.DataFrame(added)], axis=1)
    cols = [*cols, *added]
    core.validate_feature_columns(cols)
    bases = pd.DataFrame({leg: panel[[f"{prefix}_{leg}{k}" for k in (21,5,1)]].bfill(axis=1).iloc[:,0]
                          for leg in ("var", "ref")})
    y = panel[[spec.response_column.replace("fisher_z", field) for field in FIELDS]].copy()
    y.columns = ["cov", "var", "ref"]
    y /= 5 if spec.horizon == "t2" else 1
    return matrix[cols], bases, y


def encode(labels, bases, training):
    """Divide by an observable daily scale. The fallback median is training-only."""
    known = bases.fillna(bases.loc[training].median())
    if known.isna().any().any() or (known <= 0).any().any():
        raise ValueError("No usable past scale")
    denom = np.column_stack([np.sqrt(known["var"]*known.ref), known["var"], known.ref])
    norm = labels.to_numpy()/denom
    transformed = np.column_stack([np.arcsinh(norm[:,0]), np.log(norm[:,1:])])
    return norm, transformed, denom


def decode(response, arithmetic=False):
    """Return normalized moments and the unclipped and clipped implied correlations."""
    data = np.asarray(response, dtype=float)
    moments = data.copy() if arithmetic else np.column_stack([np.sinh(data[:,0]), np.exp(data[:,1:])])
    invalid = (moments[:,1:] <= 0).any(axis=1)
    corr = moments[:,0]/np.sqrt(np.maximum(moments[:,1],1e-8)*np.maximum(moments[:,2],1e-8))
    if not np.isfinite(corr).all():
        raise ValueError("Nonfinite reconstruction")
    return moments, corr, invalid, core.correlation_to_fisher(corr)


def ridge(x, y, fit, te):
    model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                          StandardScaler(), Ridge(alpha=.01 * len(fit)))
    return model.fit(x.loc[fit], y[fit]).predict(x.loc[te])


def trees(x, y, fit, te):
    out = []
    for col in y.T:
        model = rung.xgb_model(dict(max_depth=3, learning_rate=.05, min_child_weight=50,
                                    subsample=1., colsample_bytree=1., reg_lambda=10),
                               n_estimators=180, early_stopping_rounds=None, device="cpu")
        model.fit(x.loc[fit], col[fit], verbose=False)
        out.append(model.predict(x.loc[te]))
    return np.column_stack(out)


def fit(panel, spec):
    x, bases, y = prepare(panel, spec)
    z = panel[spec.response_column].to_numpy()
    chunks, audits = [], []
    for fold in CONF["folds"]:
        name = fold["name"]
        if name < "fold_06":
            continue
        tr, va, te = partitions(panel, spec, fold)
        fit = tr.append(va)
        output = frame(panel, spec, te, name)
        norm, log, denom = encode(y, bases, fit)
        expected = y["cov"]/np.sqrt(y["var"]*y.ref)
        for subset in (fit, te):
            np.testing.assert_allclose(expected.loc[subset], panel.loc[subset,spec.correlation_column], atol=1e-10)
            np.testing.assert_allclose(decode(log[subset])[-1], z[subset], atol=1e-10)
        # Bound very large normalized arithmetic labels using earlier data only.
        bounds = np.quantile(norm[fit], [.005,.995], axis=0)
        fitted = ridge(x, np.column_stack([z,log,np.clip(norm,*bounds)]), fit, te)
        tree = trees(x, np.column_stack([z,log]), fit, te)
        output["direct_ridge"], output["direct_tree"] = fitted[:,0], tree[:,0]
        for method, values in [("tree", tree[:,1:]), ("ridge", fitted[:,1:4]), ("arith", fitted[:,4:7])]:
            m, rho, invalid, p = decode(values, arithmetic=method=="arith")
            output[method] = p
            predicted = m*denom[te]
            for i, field in enumerate(("cov","var","ref")):
                output[f"{method}_{field}"] = predicted[:,i]
            errors = predicted - y.loc[te].to_numpy()
            audits.append(dict(target=spec.name, model=method, fold=name, fit=len(fit), test=len(te),
                               last_label=panel.loc[fit,spec.target_end_column or "forecast_date"].max(),
                               first_test=panel.loc[te,"forecast_date"].min(), invalid_variance=invalid.sum(),
                               outside_unit=(np.abs(rho)>1).sum(), clipped=(np.abs(rho)>.995).sum(),
                               max_reconstruction_error=np.max(abs(decode(log[te])[-1]-z[te])),
                               **{field+"_rmse":v for field,v in zip(("cov","var","ref"),np.sqrt((errors**2).mean(0))) }))
        chunks.append(output)
    common.atomic_parquet(DATA/f"{spec.name}.parquet", pd.concat(chunks, ignore_index=True))
    csv(RESULTS/spec.name/"audit.csv", audits)
    print("components", spec.name, flush=True)


def read_forecasts(t):
    raw = pd.read_parquet(DATA/f"{t}.parquet")
    for frame2 in [benchmark(t), pd.read_parquet(DATA/"psd"/f"{t}.parquet")]:
        panel = raw[INDEX].merge(frame2, on=INDEX, how="left", validate="1:1")
        keep = raw.forecast_date.ge(evidence.cal.START)
        np.testing.assert_allclose(panel.loc[keep,LABELS], raw.loc[keep,LABELS], atol=1e-10)
        for col in ("anchor", "logmatrix", "logdirect"):
            if col in panel:
                raw[col] = panel[col]
    return raw


def score(t):
    raw = read_forecasts(t)
    names = ["anchor", *METHODS, *sorted(set(DIRECT.values()))]
    for m in METHODS:
        for percent in (10,25,50):
            col = f"{m}{percent}"
            raw[col] = raw.anchor + (percent/100)*(raw[m]-raw.anchor)
            names.append(col)
    p = evidence.cal.calibrate(t, raw, names)
    verify_benchmark(t,p)
    pairs = [(m+"_joint", "anchor_joint") for m in METHODS]
    blends = [(f"{m}{k}_joint", "anchor_joint") for m in METHODS for k in (10,25,50)]
    groups = {"primary":[("tree25_joint", "anchor_joint")], "standalone":pairs, "mixtures":blends,
              "matched":[(m+"_joint",DIRECT[m]+"_joint") for m in METHODS],
              "matched_raw":[(m,DIRECT[m]) for m in METHODS],
              "direct":[(m+"_joint","anchor_joint") for m in sorted(set(DIRECT.values()))],
              "post":[(m+"_joint",m+"_joint0") for m in names],
              "previous":[(m+"_joint","prior") for m in names if m!="anchor" or t!="t2_loo"]}
    evidence.record(STAGE,t,p,groups,pairs+blends+groups["matched"]+groups["direct"],
                    [m+"_joint" for m in names], ["anchor_joint", *[m+"_joint" for m in sorted(set(DIRECT.values()))]])


def main():
    import sys
    if "--score" in sys.argv:
        for t in TARGETS:
            score(t)
        sources = [DATA/"history.parquet", hist.OUTPUT, core.resolve_training_paths(CONF).panel,
                   *[DATA/"psd"/f"{t}.parquet" for t in TARGETS]]
        common.atomic_json(RESULTS/"inputs.json", {p.as_posix():common.sha256_file(p) for p in sources})
    else:
        p = load().merge(pd.read_parquet(DATA/"history.parquet"),on=KEYS,validate="1:1",how="left")
        for t in TARGETS:
            fit(p, next(s for s in core.target_specs() if s.name==t))


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
