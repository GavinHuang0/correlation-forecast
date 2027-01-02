"""Refit independent industry models on the frozen v2 expanding-window splits."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_transfer as ft, transfer_calibration as cal
from scripts.forecast_transfer import INDEX, LABELS, CONF, core, rung, csv, common

OUTPUT = ft.OUT/"industry/base"
RESULTS = ft.ROOT/"industry/base"
MODELS = ["pooled","separate","separate_fixed","separate_local"]
FOLDS = [fold for fold in CONF["folds"] if "fold_06" <= fold["name"] <= "fold_13"]


def select_blend(y, xgb, enet):
    return min(CONF["rung_3"]["ensemble_weights_on_xgboost"],
               key=lambda w: core.mse(y, w*xgb + (1-w)*enet))


def local_blocks(panel, tr, va, te, end):
    sectors = sorted(panel.sector.unique())
    for sector in sectors:
        tr_s, va_s, te_s = (idx[panel.sector.loc[idx].eq(sector).to_numpy()]
                            for idx in (tr,va,te))
        if any(len(i)==0 for i in (tr_s,va_s,te_s)):
            raise ValueError(f"Industry missing from a fold: {sector}")
        if not (panel[end].loc[tr_s].max() < panel.forecast_date.loc[va_s].min()
                <= panel[end].loc[va_s].max() < panel.forecast_date.loc[te_s].min()):
            raise ValueError("Incomplete labels at industry fit")
        yield sector,tr_s,va_s,te_s


def penalty(train, valid, cols, label, kind="lasso"):
    return core.select_linear_hyperparameters(kind, train, valid, cols, label,
            alpha_grid=CONF["linear_alpha_grid"],l1_ratios=CONF["elastic_net_l1_ratio_grid"])[0]


def five(train, valid, test, cols, label, fixed):
    merged = pd.concat([train,valid])
    local = penalty(train,valid,cols,label)
    def pred(params):
        return core.fit_predict_linear("lasso",merged,test,cols,label,params)[0]
    fit = pred(local)
    other = fit if local == fixed else pred(fixed)
    return (fit,other,fit),dict(local_alpha=local["alpha"],fixed_alpha=fixed["alpha"])


def tree(config, n, train, cols, label, valid=None):
    args = {} if valid is None else {"eval_set":[(valid[cols],valid[label])]}
    stop = None if valid is None else CONF["rung_3"]["early_stopping_rounds"]
    fit = rung.xgb_model(config,n_estimators=n,early_stopping_rounds=stop,device="cpu")
    fit.set_params(n_jobs=2)
    fit.fit(train[cols],train[label],verbose=False,**args)
    return fit


def one(train,valid,test,cols,label,fixed):
    """Local coefficients with shared, partially local or entirely local tuning."""
    fit, weight = fixed
    cfg = fit["selected_candidate"]["config"]
    rounds = fit["final_n_estimators"]
    params = fit["elastic_net_parameters_for_ensemble"]
    merged = pd.concat([train,valid])
    y = valid[label].to_numpy()
    def linear(tr, te, parameters):
        return core.fit_predict_linear("elastic_net",tr,te,cols,label,parameters)[0]
    pred_v = tree(cfg,rounds,train,cols,label).predict(valid[cols])
    w = select_blend(y, pred_v, linear(train,valid,params))
    pred_t = tree(cfg,rounds,merged,cols,label).predict(test[cols])
    pred_e = linear(merged,test,params)
    shared = weight*pred_t+(1-weight)*pred_e
    blend = w*pred_t+(1-w)*pred_e

    # Four trees with validation early stopping and an independent Elastic Net search.
    options = CONF["rung_3"]
    candidates = []
    for i,c in enumerate(options["candidate_configs"]):
        model = tree(c,options["n_estimators"],train,cols,label,valid)
        pred = model.predict(valid[cols])
        candidates.append((core.mse(y,pred),i,int(model.best_iteration)+1,pred))
    _,idx,n,best_v = min(candidates,key=lambda r:r[0])
    c = options["candidate_configs"][idx]
    local = penalty(train,valid,cols,label,"elastic_net")
    wl = select_blend(y,best_v,linear(train,valid,local))
    best_t = tree(c,n,merged,cols,label).predict(test[cols])
    local_fit = wl*best_t+(1-wl)*linear(merged,test,local)
    return (blend,shared,local_fit),dict(
        fixed_weight=weight,blend_weight=w,local_weight=wl,
        fixed_candidate=fit["selected_candidate"]["candidate_id"],local_candidate=idx,
        fixed_trees=rounds,local_trees=n,
        fixed_alpha=params["alpha"],fixed_ratio=params["l1_ratio"],
        local_alpha=local["alpha"],local_ratio=local["l1_ratio"])


def pooled_file(t):
    return cal.PEER_CORE if t=="t2_loo" else ft.OUT/"transfer"/f"{t}.parquet"


def run_target(panel,spec,pool):
    t, label = spec.name,spec.response_column
    short = t.startswith("t1")
    base = "brief_mix" if short else "fisher_rth_lasso" if t=="t2_loo" else "brief_lasso"
    end = spec.target_end_column or "forecast_date"
    raw, rich, simple = ft.matrices(panel,spec)["brief"]
    cols = rich if short else simple
    if t=="t2_loo":
        # Use the original archived lag names to rule out any floating-point replay drift.
        cols = list(spec.core_features)+["loo_rth_rc_d","loo_rth_rc_w","loo_rth_rc_m"]
        raw[cols[-3:]] = core.correlation_to_fisher(panel[cols[-3:]])
        np.testing.assert_allclose(raw[cols].to_numpy(),raw[simple].to_numpy(),atol=1e-10,rtol=0)
    core.validate_feature_columns(cols)
    matrix = raw[cols+[label]]
    archive = pd.read_parquet(pooled_file(t),columns=[*INDEX,*LABELS,base],
           filters=[("fold","in",[f["name"] for f in FOLDS])]).set_index(INDEX)
    if not archive.index.is_unique:
        raise ValueError("Duplicate pooled archive keys")
    if short:
        fits, blends = ft.locked_fits(t)
    records,frames = [],[]
    for fold in FOLDS:
        name = fold["name"]
        tr, va, te = ft.partitions(panel,spec,fold)
        d = ft.frame(panel,spec,te,name)
        d["end_date"] = panel.loc[te,end]
        original = archive.loc[pd.MultiIndex.from_frame(d[INDEX])]
        np.testing.assert_allclose(d[LABELS],original[LABELS],rtol=0,atol=1e-12)
        d["pooled"] = original[base].to_numpy()
        if short:
            fixed = fits[name],blends[name]["selected_weight"]["xgboost_weight"]
            if fits[name]["final_fit_rows"] != len(tr)+len(va):
                raise ValueError("Different pooled tuning support")
        else:
            fixed = penalty(matrix.loc[tr],matrix.loc[va],cols,label)
            replay = core.fit_predict_linear("lasso",matrix.loc[tr.append(va)],matrix.loc[te],
                                             cols,label,fixed)[0]
            np.testing.assert_allclose(replay,d.pooled,rtol=0,atol=1e-10)
        tasks = []
        for sector, i, j, k in local_blocks(panel,tr,va,te,end):
            task = pool.submit(one if short else five,matrix.loc[i],matrix.loc[j],
                               matrix.loc[k,cols],cols,label,fixed)
            tasks.append((sector,i,j,k,task))
        for sector, i, j, k, task in tasks:
            preds, metadata = task.result()
            for key,pred in zip(MODELS[1:],preds,strict=True):
                d.loc[k,key] = pred
            records.append(dict(target=t,fold=name,sector=sector,features=len(cols),
                train=len(i),validation=len(j),test=len(k),
                train_dates=panel.forecast_date.loc[i].nunique(),
                validation_dates=panel.forecast_date.loc[j].nunique(),
                test_dates=panel.forecast_date.loc[k].nunique(),
                last_train_label=panel[end].loc[i].max(),first_validation=panel.forecast_date.loc[j].min(),
                last_validation_label=panel[end].loc[j].max(),first_test=panel.forecast_date.loc[k].min(),
                **metadata))
        frames.append(d)
        print(t,name,len(d),flush=True)
    out = pd.concat(frames,ignore_index=True)[[*INDEX,"target",*LABELS,"end_date",*MODELS]]
    if (len(out)!=len(archive) or out.duplicated(INDEX).any()
            or not np.isfinite(out[MODELS]).all().all() or out.end_date.max()>pd.Timestamp("2026-06-30")):
        raise ValueError("Unexpected model support")
    path = OUTPUT/f"{t}.parquet"
    common.atomic_parquet(path,out)
    csv(RESULTS/f"{t}.csv",records)
    print("ready",path,flush=True)
    return path


def run():
    panel = ft.load()
    sources = [ft.PATHS.panel,ft.PROTOCOL,ft.hist.OUTPUT,ft.RUNG/"fits.json",
               ft.RUNG/"ensemble_diagnostics.json"]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for spec in sorted(core.target_specs(),key=lambda s:s.name.startswith("t1")):
            path = run_target(panel,spec,pool)
            sources.extend([pooled_file(spec.name),path])
    common.atomic_json(RESULTS/"audit.json",{p.as_posix():common.sha256_file(p) for p in sources})


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        run()
