"""Roll training lengths in the one-session blend and five-session Lasso."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_transfer as ft, industry_base as base
from scripts.forecast_transfer import INDEX, LABELS, CONF, core, rung, csv, common

OUTPUT = ft.OUT/"learning/native"
RESULTS = ft.ROOT/"learning/native"
YEARS = (1, 2, 3, 5, "all")
TREE = CONF["rung_3"]
PARAMS = TREE["candidate_configs"][0]
MODELS = [f"{kind}_{n}" for n in YEARS for kind in ("pooled","separate")]


def clip(dates, tr, va, fold, years):
    """Use announced half-year boundaries. Validation is inside every history."""
    test = pd.Timestamp(fold["test_start"])
    earliest = pd.Timestamp(fold["train_start"])
    requested = earliest if years=="all" else test-pd.DateOffset(years=years)
    if not dates.loc[va].between(requested,test,inclusive="left").all():
        raise ValueError("Validation outside rolling interval")
    keep = tr[dates.loc[tr].ge(requested)]
    if keep.empty:
        raise ValueError("No training rows in window")
    return keep, requested, requested<earliest


def tree(train, cols, label, n, valid=None):
    opts = {} if valid is None else {"eval_set":[(valid[cols],valid[label])]}
    model = rung.xgb_model(PARAMS,n_estimators=n,device="cpu",
        early_stopping_rounds=None if valid is None else TREE["early_stopping_rounds"])
    model.set_params(n_jobs=1)
    model.fit(train[cols],train[label],verbose=False,**opts)
    return model


def estimate(train, valid, test, cols, label, short):
    """Only predictors are passed for the held-out predictions."""
    kind = "elastic_net" if short else "lasso"
    params = base.penalty(train,valid,cols,label,kind)
    fit = pd.concat([train,valid],ignore_index=True)
    w,n = 0.,0
    if short:
        model = tree(train,cols,label,TREE["n_estimators"],valid)
        n = int(model.best_iteration)+1
        linear = core.fit_predict_linear(kind,train,valid,cols,label,params)[0]
        w = base.select_blend(valid[label].to_numpy(),model.predict(valid[cols]),linear)
    pred = np.zeros(len(test))
    if w<1:
        pred += (1-w)*core.fit_predict_linear(kind,fit,test,cols,label,params)[0]
    if w>0:
        pred += w*tree(fit,cols,label,n).predict(test[cols])
    return pred, dict(alpha=params["alpha"],ratio=params.get("l1_ratio",1.),trees=n,tree_weight=w)


def run_target(panel, spec, pool):
    t, label = spec.name,spec.response_column
    short = t.startswith("t1")
    end = spec.target_end_column or "forecast_date"
    data,rich,simple = ft.matrices(panel,spec)["brief"]
    cols = rich if short else simple
    if t=="t2_loo":
        cols = list(spec.core_features)+["loo_rth_rc_d","loo_rth_rc_w","loo_rth_rc_m"]
        data[cols[-3:]] = core.correlation_to_fisher(panel[cols[-3:]])
        np.testing.assert_allclose(data[cols],data[simple],atol=1e-10,rtol=0)
    core.validate_feature_columns(cols)
    dates,ends = panel.forecast_date,panel[end]
    matrix = data[cols+[label]]
    logs,parts = [],[]
    for fold in base.FOLDS:
        key = fold["name"]
        tr,va,te = ft.partitions(panel,spec,fold)
        out = ft.frame(panel,spec,te,key)
        blocks = [("pooled",tr,va,te),*base.local_blocks(panel,tr,va,te,end)]
        cached, work = {}, []
        for years in YEARS:
            for sector,i,j,k in blocks:
                fit,date,clipped = clip(dates,i,j,fold,years)
                if not ends.loc[fit].max()<dates.loc[j].min()<=ends.loc[j].max()<dates.loc[k].min():
                    raise ValueError("Non-mature window")
                # Distinct calendar requests may become identical in 2022 H2.
                task_key = (sector,fit[0],len(fit))
                if task_key not in cached:
                    cached[task_key] = pool.submit(estimate,matrix.loc[fit],matrix.loc[j],
                                                   matrix.loc[k,cols],cols,label,short)
                work.append((years,sector,date,clipped,fit,j,k,cached[task_key]))
        for years,sector,date,clipped,i,j,k,job in work:
            pred, record = job.result()
            model = ("pooled_" if sector=="pooled" else "separate_")+str(years)
            out.loc[k,model] = pred
            logs.append(dict(target=t,fold=key,sector=sector,years=years,
                    requested_start=date,clipped_by_archive=clipped,
                    first_train=dates[i].min(),last_train_label=ends[i].max(),
                    first_valid=dates[j].min(),last_valid_label=ends[j].max(),first_test=dates[k].min(),
                    last_test_label=ends[k].max(),train_dates=dates[i].nunique(),
                    validation_dates=dates[j].nunique(),test_dates=dates[k].nunique(),
                    train=len(i),validation=len(j),test=len(k),**record))
        parts.append(out)
        print(t,key,len(out),flush=True)
    output = pd.concat(parts,ignore_index=True)[[*INDEX,"target",*LABELS,*MODELS]]
    if (output.duplicated(INDEX).any() or not np.isfinite(output[MODELS]).all().all()
            or output.forecast_date.max()>pd.Timestamp("2026-06-30")):
        raise ValueError("Incomplete test output")
    original = pd.read_parquet(base.OUTPUT/f"{t}.parquet")
    pd.testing.assert_frame_equal(output[[*INDEX,*LABELS]],original[[*INDEX,*LABELS]])
    if not short:
        np.testing.assert_allclose(output[["pooled_all","separate_all"]],
                                   original[["pooled","separate"]],rtol=0,atol=1e-10)
    dest = OUTPUT/f"{t}.parquet"
    common.atomic_parquet(dest,output)
    csv(RESULTS/f"{t}.csv",logs)
    print("ready",dest,flush=True)
    return dest, cols


def main():
    panel = ft.load()
    source = [ft.PROTOCOL,ft.PATHS.panel,ft.hist.OUTPUT]
    cols = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for spec in sorted(core.target_specs(),key=lambda s:s.name.startswith("t1")):
            path,cols[spec.name] = run_target(panel,spec,pool)
            source.extend([path,base.OUTPUT/f"{spec.name}.parquet"])
    common.atomic_json(RESULTS/"audit.json",dict(years=list(YEARS),tree=PARAMS,features=cols,
                        files={p.as_posix():common.sha256_file(p) for p in source}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
