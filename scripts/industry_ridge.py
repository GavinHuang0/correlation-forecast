"""Compare pooled, joint industry-deviation and completely local direct ridge fits."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts import forecast_transfer as ft

RESULTS = ft.ROOT / "industry/ridge"
OUTPUT = ft.OUT / "industry/ridge"
# Mean loss plus penalty times squared coefficient norm. Same candidates everywhere.
GRID = (1e-5, *ft.CONF["linear_alpha_grid"], .3, 1., 3., 10., 100.)
MODELS = ("pooled", "partial", "separate")


def scale(train, test):
    """Fit every transformation on the fitting rows alone. Prepend a constant."""
    impute = SimpleImputer(strategy="median", keep_empty_features=True)
    x = impute.fit_transform(train)
    normalize = StandardScaler().fit(x)
    def design(array):
        return np.column_stack((np.ones(len(array)), normalize.transform(array)))
    return design(x), design(impute.transform(test))


def predict(x, y, v, alphas, fit_groups=None, eval_groups=None, shared=None):
    """Solve a single joint system for each penalty, via block cross-products."""
    n, k = x.shape
    groups = [] if shared is None else sorted(np.unique(fit_groups))
    if groups and set(np.unique(eval_groups))-set(groups):
        raise ValueError("Industry missing from fit")
    size = k*(1+len(groups))
    gram, rhs = np.zeros((size,size)), np.zeros(size)
    gram[:k,:k], rhs[:k] = x.T@x, x.T@y
    design = np.zeros((len(v),size))
    design[:,:k] = v
    for j, sector in enumerate(groups,1):
        rows, tests = fit_groups==sector, eval_groups==sector
        block = slice(j*k,(j+1)*k)
        local = x[rows]
        gram[block,block] = gram[block,:k] = gram[:k,block] = local.T@local
        rhs[block] = local.T@y[rows]
        design[tests,block] = v[tests]
    forecasts = []
    for alpha in alphas:
        penalty = np.full(size,n*(alpha if shared is None else shared),dtype=float)
        penalty[0] = 0.
        if groups:
            penalty[k:] = n*alpha/len(groups)
        coef = np.linalg.solve(gram+np.diag(penalty),rhs)
        forecasts.append(design@coef)
    return np.column_stack(forecasts)


def compare(features, response, sectors, train, valid, test):
    """Select penalties without any outer responses, then refit on train plus validation."""
    labels = sorted(np.unique(sectors[train]))
    if any(set(np.unique(sectors[r]))!=set(labels) for r in [valid,test]):
        raise ValueError("Industry unavailable in at least one partition")
    audit, forecasts = [], {}
    both = np.r_[train,valid]
    def fit(i,j,sector,base=None):
        x,v = scale(features[i],features[j])
        full = sector is None
        def run(a,b,raw,new,grid):
            return predict(raw,response[a],new,grid,sectors[a],sectors[b],shared=base)
        pred = run(i,j,x,v,GRID)
        error = np.mean((pred-response[j,None])**2,axis=0)
        if not np.isfinite(error).all():
            raise ValueError("Missing validation result")
        best = int(error.argmin())
        alpha = GRID[best]
        a = both if full else both[sectors[both]==sector]
        b = test if full else test[sectors[test]==sector]
        x,v = scale(features[a],features[b])
        model = ("pooled" if base is None else "partial") if full else "separate"
        audit.append(dict(model=model,industry="all" if full else sector,train=len(i),
                          validation=len(j),refit=len(a),test=len(b),alpha=alpha,shared=base,
                          validation_mse=error[best]))
        return run(a,b,x,v,[alpha])[:,0],alpha

    forecasts["pooled"], shared = fit(train,valid,None)
    forecasts["partial"], _ = fit(train,valid,None,shared)
    forecasts["separate"] = np.full(len(test),np.nan)
    for sector in labels:
        local, _ = fit(train[sectors[train]==sector],valid[sectors[valid]==sector],sector)
        forecasts["separate"][sectors[test]==sector] = local
    return forecasts, audit


def run(panel, spec):
    data, _, cols = ft.matrices(panel,spec)["brief"]
    ft.core.validate_feature_columns(cols)
    if len(cols)!=25 or not panel.index.equals(pd.RangeIndex(len(panel))):
        raise ValueError("Unexpected inputs")
    features = data[cols].to_numpy(float)
    response = data[spec.response_column].to_numpy(float)
    sectors = panel.sector.to_numpy()
    ends = panel[spec.target_end_column or "forecast_date"]
    parts, audit = [], []
    for fold in ft.CONF["folds"]:
        name = fold["name"]
        if not "fold_06" <= name <= "fold_13":
            continue
        tr,va,te = [r.to_numpy() for r in ft.partitions(panel,spec,fold)]
        forecasts, records = compare(features,response,sectors,tr,va,te)
        output = ft.frame(panel,spec,te,name)
        for model in MODELS:
            output[model] = forecasts[model]
        for record in records:
            audit.append(dict(target=spec.name, fold=name, last_train_label=ends.loc[tr].max(),
                              first_validation=panel.forecast_date.loc[va].min(),
                              last_validation_label=ends.loc[va].max(),
                              first_test=output.forecast_date.min(),last_test_label=ends.loc[te].max(),**record))
        parts.append(output)
    result = pd.concat(parts,ignore_index=True)
    if (result.duplicated(ft.INDEX).any() or result.isna().any().any()
            or not np.isfinite(result[list(MODELS)]).all().all()):
        raise ValueError("Invalid test panel")
    dest = OUTPUT/f"{spec.name}.parquet"
    ft.common.atomic_parquet(dest,result)
    print(spec.name,len(result),flush=True)
    return audit,cols,dest


def main():
    panel = ft.load()
    if panel.forecast_date.max()>pd.Timestamp("2026-06-30"):
        raise ValueError("Experiment restricted to historical archive")
    files = [ft.PROTOCOL,ft.PATHS.panel,ft.hist.OUTPUT]
    audit, columns = [], {}
    for spec in ft.core.target_specs():
        rows,columns[spec.name],path = run(panel,spec)
        audit.extend(rows)
        files.append(path)
    ft.csv(RESULTS/"fits.csv",audit)
    ft.common.atomic_json(RESULTS/"audit.json",dict(grid=list(GRID),features=columns,
                        files={p.as_posix():ft.common.sha256_file(p) for p in files}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
