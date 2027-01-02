"""Cross-industry six-stock placebo groups, preserving the actual forecast targets."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_transfer as ft, industry_base as base
from scripts.forecast_transfer import INDEX, LABELS, common, core, csv

SEEDS = (101,202,303)
OUTPUT = ft.OUT/"industry/placebo"
RESULTS = ft.ROOT/"industry/placebo"


def groups(panel):
    names = panel[["sector","stock"]].drop_duplicates().sort_values(["sector","stock"]).reset_index(drop=True)
    if names.stock.nunique()!=30 or len(names)!=30 or not names.groupby("sector").size().eq(6).all():
        raise ValueError("Expected five fixed industries of six unique stocks")
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        repeated = rng.permutation(5)
        ids = [rng.permutation([0,1,2,3,4,n])+1 for n in repeated]
        names[f"mix{seed}"] = np.concatenate(ids)
    return names


def fit(train, valid, test, cols, label, cfg):
    merged = pd.concat([train,valid])
    if cfg is None:
        params = base.penalty(train,valid,cols,label)
        return core.fit_predict_linear("lasso",merged,test,cols,label,params)[0],params
    def tree(tr,te):
        return base.tree(cfg["selected_candidate"]["config"],cfg["final_n_estimators"],
                         tr,cols,label).predict(te[cols])
    def linear(tr,te):
        return core.fit_predict_linear("elastic_net",tr,te,cols,label,
            cfg["elastic_net_parameters_for_ensemble"])[0]
    w = base.select_blend(valid[label].to_numpy(),tree(train,valid),linear(train,valid))
    prediction = w*tree(merged,test)+(1-w)*linear(merged,test)
    return prediction,dict(weight=w)


def run_target(panel,spec,split_panels,pool):
    t,label = spec.name,spec.response_column
    short = t.startswith("t1")
    end = spec.target_end_column or "forecast_date"
    raw,rich,simple = ft.matrices(panel,spec)["brief"]
    cols = rich if short else simple
    if t=="t2_loo":
        cols = list(spec.core_features)+["loo_rth_rc_d","loo_rth_rc_w","loo_rth_rc_m"]
        raw[cols[-3:]] = core.correlation_to_fisher(panel[cols[-3:]])
        np.testing.assert_allclose(raw[cols],raw[simple],atol=1e-10,rtol=0)
    core.validate_feature_columns(cols)
    matrix = raw[cols+[label]]
    fixed = ft.locked_fits(t)[0] if short else {}
    frames,records = [],[]
    for fold in base.FOLDS:
        name = fold["name"]
        tr,va,te = ft.partitions(panel,spec,fold)
        d = ft.frame(panel,spec,te,name)
        d["end_date"] = panel.loc[te,end]
        tasks = []
        for key,membership in split_panels.items():
            for group,i,j,k in base.local_blocks(membership,tr,va,te,end):
                if not panel.loc[j,"sector"].eq("Semiconductors").any():
                    raise ValueError("Missing validation coverage")
                task = pool.submit(fit,matrix.loc[i],matrix.loc[j],matrix.loc[k,cols],
                                   cols,label,fixed[name] if short else None)
                tasks.append((key,group,i,j,k,task))
        for key,group,i,j,k,task in tasks:
            preds,hp = task.result()
            d.loc[k,key] = preds
            records.append(dict(target=t,fold=name,partition=key,group=group,
                           train=len(i),validation=len(j),test=len(k),
                           validation_dates=panel.loc[j,"forecast_date"].nunique(),
                           last_train_label=panel.loc[i,end].max(),
                           first_validation=panel.loc[j,"forecast_date"].min(),
                           last_validation_label=panel.loc[j,end].max(),
                           first_test=panel.loc[k,"forecast_date"].min(),**hp))
        frames.append(d)
        print(t,name,flush=True)
    keys = [*INDEX,"target",*LABELS,"end_date"]
    out = pd.concat(frames,ignore_index=True)[keys+list(split_panels)]
    old = pd.read_parquet(base.OUTPUT/f"{t}.parquet",columns=keys)
    pd.testing.assert_frame_equal(out[keys],old,check_exact=True)
    if out.duplicated(INDEX).any() or not np.isfinite(out[list(split_panels)]).all().all():
        raise ValueError("Invalid placebo output")
    path = OUTPUT/f"{t}.parquet"
    common.atomic_parquet(path,out)
    csv(RESULTS/f"{t}.csv",records)
    print("ready",path,flush=True)
    return path


def run():
    panel = ft.load()
    ids = groups(panel)
    csv(RESULTS/"assignments.csv",ids)
    membership = panel[["forecast_date","target_etf_t2_end_date","target_loo_t2_end_date"]]
    partitions = {f"mix{seed}":membership.assign(sector=panel.stock.map(ids.set_index("stock")[f"mix{seed}"]))
                  for seed in SEEDS}
    files = [ft.PATHS.panel,ft.PROTOCOL,ft.hist.OUTPUT,ft.RUNG/"fits.json",RESULTS/"assignments.csv"]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for spec in sorted(core.target_specs(),key=lambda s:s.name.startswith("t1")):
            path = run_target(panel,spec,partitions,pool)
            files.extend([base.OUTPUT/f"{spec.name}.parquet",path])
    common.atomic_json(RESULTS/"audit.json",{p.as_posix():common.sha256_file(p) for p in files})


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        run()
