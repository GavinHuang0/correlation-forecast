"""Training-only universe expansion, with unchanged test rows and forecasts for calibration."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_transfer as ft, industry_base as base, learning_native as native
from scripts.expansion_prices import CONFIG, symbols

DATA, DEST = ft.OUT/"expansion", ft.ROOT/"expansion"
CORE, CONTEXT = DATA/"core.parquet", DATA/"context.parquet"
VARIANTS = ("6","8a","8b","10","10fixed")
MODELS = ("pooled","separate")
FITS = [m+"_"+v for v in VARIANTS for m in MODELS]
STAMP = ["sector","forecast_date"]


def designs():
    additions = set(symbols())
    groups = json.loads(CONFIG.read_text(encoding="utf-8"))["sectors"]
    orig = {s for g in groups for s in g["stocks"]}
    a = {s for g in groups for s in g["add"][:2]}
    b = {s for g in groups for s in g["add"][2:]}
    if len(orig)!=30 or len(a)!=10 or len(b)!=10 or a|b!=additions or a&b:
        raise ValueError("Inconsistent groups")
    return {"6":orig, "8a":orig|a, "8b":orig|b, "10":orig|additions}


def panel(controls=False):
    # The BEA flag is outside both model feature sets and the new context file.
    old = ft.load().drop(columns="bea_release_day")
    groups = designs()
    if set(old.stock)!=groups["6"] or not old.groupby(STAMP).size().eq(6).all():
        raise ValueError("Unexpected original universe")
    if controls:
        return old
    core = pd.read_parquet(CORE)
    context = pd.read_parquet(CONTEXT)
    extra = core.merge(context, on=ft.KEYS, how="left", validate="1:1", indicator=True)
    if not extra.pop("_merge").eq("both").all() or set(extra.stock)!=groups["10"]-groups["6"]:
        raise ValueError("Incomplete context or missing additional stocks")
    available = pd.MultiIndex.from_frame(old[STAMP])
    if not pd.MultiIndex.from_frame(extra[STAMP]).isin(available).all():
        raise ValueError("Stock from a new industry-date")
    if set(old)!=set(extra):
        raise ValueError(f"Changed schema: {set(old)^set(extra)}")
    extra = extra[old.columns].astype(old.dtypes)
    data = pd.concat([old,extra], ignore_index=True).sort_values(ft.KEYS).reset_index(drop=True)
    ft.core.validate_panel_information_set(data)
    if data.forecast_date.max()>pd.Timestamp(ft.CONF["modeling_period_end"]):
        raise ValueError("Date outside development period")
    pd.testing.assert_frame_equal(old, data.loc[data.stock.isin(groups["6"])].reset_index(drop=True),
                                  check_exact=True)
    return data


def blocks(p, spec, fold, original):
    """Admit additions only to training/validation on original eligible industry-dates."""
    idx = ft.core.split_masks(p,spec,fold)
    dates = pd.MultiIndex.from_frame(p[STAMP])
    def eligible(mask):
        keep = mask & original
        return p.index[mask & dates.isin(dates[keep])]
    tr,va = (eligible(idx[part]) for part in ("train","validation"))
    te = p.index[idx["test"] & original]
    end = spec.target_end_column or "forecast_date"
    if not (p.loc[tr,end].max() < p.loc[va,"forecast_date"].min() <= p.loc[va,end].max()
            < p.loc[te,"forecast_date"].min() and p.loc[te,end].max()<=pd.Timestamp(fold["test_end"])):
        raise ValueError("Window overlap")
    return tr,va,te


def frozen_predict(fit,test,cols,label,short,params):
    """Refit all coefficients and preprocessing, retaining the original six-name choices."""
    kind = "elastic_net" if short else "lasso"
    penalty = {"alpha":params["alpha"]}
    if short:
        penalty["l1_ratio"] = params["ratio"]
    w = params["tree_weight"]
    pred = np.zeros(len(test))
    if w < 1:
        pred += (1-w)*ft.core.fit_predict_linear(kind,fit,test,cols,label,penalty)[0]
    if w > 0:
        pred += w*native.tree(fit,cols,label,params["trees"]).predict(test[cols])
    return pred


def matrix(p,spec):
    frame,rich,simple = ft.matrices(p,spec)["brief"]
    cols = rich if spec.name.startswith("t1") else simple
    if spec.name=="t2_loo":
        cols = [*spec.core_features, "loo_rth_rc_d","loo_rth_rc_w","loo_rth_rc_m"]
        frame[cols[-3:]] = ft.core.correlation_to_fisher(p[cols[-3:]])
        np.testing.assert_allclose(frame[cols],frame[simple],atol=1e-10,rtol=0)
    ft.core.validate_feature_columns(cols)
    if len(cols)!=(59 if spec.name.startswith("t1") else 25) or np.isinf(frame[cols]).any().any():
        raise ValueError("Invalid design matrix")
    return frame[cols+[spec.response_column]], cols


def target(p,spec,pool,controls=False):
    t = spec.name
    short = t.startswith("t1")
    sets = designs()
    keep = {key:p.stock.isin(stocks) for key,stocks in sets.items()}
    data,cols = matrix(p,spec)
    y = spec.response_column
    end = spec.target_end_column or "forecast_date"
    tag = "control" if controls else "base"
    path = DATA/tag/f"{t}.parquet"
    log_path = DEST/tag/f"{t}.csv"
    old_path = native.OUTPUT/f"{t}.parquet"
    original = pd.read_parquet(old_path)
    if not controls:
        stored = json.loads((DEST/"control"/f"{t}.json").read_text(encoding="utf-8"))
    parts,logs,parameters = [],[],{}
    for fold in base.FOLDS:
        name = fold["name"]
        tr, va, te = blocks(p,spec,fold,keep["6"])
        test = ft.frame(p,spec,te,name)
        cols_out = [m+"_6" for m in MODELS]
        if not controls:
            control = original.loc[original.fold.eq(name)].reset_index(drop=True)
            pd.testing.assert_frame_equal(test[ft.INDEX+ft.LABELS].reset_index(drop=True),
                                          control[ft.INDEX+ft.LABELS])
            test[cols_out] = control[[m+"_all" for m in MODELS]].to_numpy()
        tasks = []
        groups = [("pooled",tr,va,te),*base.local_blocks(p,tr,va,te,end)]
        for sector,i,j,k in groups:
            tag_model = "pooled" if sector=="pooled" else "separate"
            x_test = data.loc[k,cols]
            for variant in (("6",) if controls else ("10","8a","8b")):
                a,b = (idx[keep[variant].loc[idx].to_numpy()] for idx in (i,j))
                n = len(sets[variant]) if sector=="pooled" else len(sets[variant])//5
                if p.loc[a,"stock"].nunique()!=n or p.loc[b,"stock"].nunique() < (30 if sector=="pooled" else 6):
                    raise ValueError(f"Missing training names {t} {sector} {variant} {name}")
                train,valid = data.loc[a],data.loc[b]
                job = pool.submit(native.estimate,train,valid,x_test,cols,y,short)
                tasks.append((sector,tag_model,variant,a,b,k,job))
                if variant=="10":
                    rule = stored[name][sector]
                    def fixed(fit,te_data,settings):
                        return frozen_predict(fit,te_data,cols,y,short,settings),settings
                    fixed_job = pool.submit(fixed,pd.concat([train,valid],ignore_index=True),x_test,rule)
                    tasks.append((sector,tag_model,"10fixed",a,b,k,fixed_job))
        parameters[name] = {}
        for sector,method,v,a,b,k,task in tasks:
            pred,meta = task.result()
            test.loc[k,method+"_"+v] = pred
            if controls:
                parameters[name][sector] = meta
            logs.append(dict(target=t,fold=name,sector=sector,variant=v,
                        train=len(a),valid=len(b),test=len(k),
                        train_stocks=p.loc[a,"stock"].nunique(),valid_stocks=p.loc[b,"stock"].nunique(),
                        test_stocks=p.loc[k,"stock"].nunique(),first_train=p.loc[a,"forecast_date"].min(),
                        last_train=p.loc[a,end].max(),first_valid=p.loc[b,"forecast_date"].min(),
                        last_valid=p.loc[b,end].max(),first_test=p.loc[k,"forecast_date"].min(),
                        last_test=p.loc[k,end].max(),**meta))
        parts.append(test)
        print(tag,t,name,len(test),flush=True)
    forecasts = cols_out if controls else FITS
    output = pd.concat(parts,ignore_index=True)[[*ft.INDEX,"target",*ft.LABELS,*forecasts]]
    if output.duplicated(ft.INDEX).any() or not np.isfinite(output[forecasts]).all().all():
        raise ValueError("Missing forecast")
    pd.testing.assert_frame_equal(output[ft.INDEX+ft.LABELS],original[ft.INDEX+ft.LABELS])
    np.testing.assert_allclose(output[cols_out],original[[m+"_all" for m in MODELS]],rtol=0,atol=1e-10)
    if controls:
        ft.common.atomic_json(DEST/tag/f"{t}.json",parameters)
    ft.common.atomic_parquet(path,output)
    ft.csv(log_path,logs)
    return [old_path, path, log_path, DEST/"control"/f"{t}.json"]


def run(controls=False,workers=4):
    p = panel(controls)
    tag = "control" if controls else "base"
    files = [CONFIG,ft.PATHS.panel,ft.hist.OUTPUT,ft.PROTOCOL]
    if not controls:
        files += [CORE,CONTEXT]
        audit = json.loads((DEST/"control/audit.json").read_text(encoding="utf-8"))
        for f,digest in audit["files"].items():
            if ft.common.sha256_file(Path(f))!=digest:
                raise ValueError(f"Control changed {f}")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for spec in sorted(ft.core.target_specs(),key=lambda s:s.name.startswith("t1")):
            files.extend(target(p,spec,pool,controls))
    ft.common.atomic_json(DEST/tag/"audit.json",dict(rows=len(p),tree=native.PARAMS,
                         files={f.as_posix():ft.common.sha256_file(f) for f in files}))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.controls,args.workers)
