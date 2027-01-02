"""1F.2. Compare actual refits on the unchanged and extended universes."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_transfer as ft, industry_forecasts as ind
from scripts import expansion_fit as ex, learning_native as native, adapt_fit as adapt
from scripts.forecast_transfer import INDEX, LABELS, csv, common

ROOT,OUT=ft.ROOT/"extension",ft.OUT/"extension"
START=pd.Timestamp(ft.CONF["modeling_period_start"])
END=pd.Timestamp("2026-06-30")
DATE="forecast_date"
SEMI="Semiconductors"
FOLDS=tuple(f for f in ft.CONF["folds"] if f["name"]<="fold_13")
PANEL=OUT/"training.parquet"
CASES=("short","warm","four","all")
SOURCES=[ft.PATHS.panel,ft.PROTOCOL,ft.hist.OUTPUT,ft.RUNG/"fits.json",ft.RUNG/"ensemble_diagnostics.json"]


def training_mask(p,case):
    """The additional window changes training labels only. The test and validation masks stay fixed."""
    d=p[DATE]
    usual=d>=START
    permitted=p.sector.ne(SEMI)
    if case=="control":
        return usual
    if case=="plus":
        return d.notna()
    if case=="all":
        return d.notna() & ~p.loo_only
    if case not in CASES:
        raise ValueError(case)
    first={"short":START-pd.DateOffset(years=1),"warm":pd.Timestamp("2016-01-04"),
           "four":pd.Timestamp("2013-01-01")}[case]
    return usual | (permitted & d.ge(first))


def tuned_params(t):
    """Fold-specific choices of the previous reference. All settings predate evaluation."""
    if t.startswith("t1"):
        fits,diag=ft.locked_fits(t)
        local=pd.read_csv(ind.ROOT/f"industry/base/{t}.csv")
        params={}
        for f in native.base.FOLDS:
            name=f["name"]
            row=fits[name]
            params[name]={"pooled":dict(alpha=row["elastic_net_parameters_for_ensemble"]["alpha"],
                ratio=row["elastic_net_parameters_for_ensemble"]["l1_ratio"],
                config=row["selected_candidate"]["candidate_id"],trees=row["final_n_estimators"],jobs=4,
                tree_weight=diag[name]["selected_weight"]["xgboost_weight"])}
            for a in local.loc[local.fold==name].itertuples():
                params[name][a.sector]=dict(alpha=a.local_alpha,ratio=a.local_ratio,config=a.local_candidate,jobs=2,
                                            trees=a.local_trees,tree_weight=a.local_weight)
        return params
    return json.loads((ex.DEST/f"control/{t}.json").read_bytes())


def frozen(train,test,cols,y,short,param):
    if not short:
        return ex.frozen_predict(train,test,cols,y,False,param)
    w=param["tree_weight"]
    values=np.zeros(len(test))
    if w<1:
        args=dict(alpha=param["alpha"],l1_ratio=param["ratio"])
        values+=(1-w)*ft.core.fit_predict_linear("elastic_net",train,test,cols,y,args)[0]
    if w>0:
        config=native.TREE["candidate_configs"][param["config"]]
        model=native.rung.xgb_model(config,n_estimators=param["trees"],device="cpu",early_stopping_rounds=None)
        # Preserve the reference tree's subsampling stream for both fits.
        model.set_params(n_jobs=param["jobs"])
        model.fit(train[cols],train[y],verbose=False)
        values+=w*model.predict(test[cols])
    return values


def estimate(data,cols,y,is_one,i,j,k,rule,settings):
    tr,v,te=data.loc[i],data.loc[j],data.loc[k,cols]
    if rule=="fixed":
        return frozen(pd.concat([tr,v],ignore_index=True),te,cols,y,is_one,settings),settings
    return native.estimate(tr,v,te,cols,y,is_one)


def designs(p,spec):
    narrow,cols=ex.matrix(p,spec)
    out={"native":(narrow,cols),"fixed":(narrow,cols)}
    if spec.name.startswith("t2"):
        data,wide,_=ft.matrices(p,spec)["brief"]
        ft.core.validate_feature_columns(wide)
        if len(wide)!=59:
            raise ValueError("Incomplete full model")
        out["wide"]=(data[wide+[spec.response_column]],wide)
    return out


def fit_target(p,spec,mode,pool):
    """Refit all available histories. Reuse identical local fits within a half only."""
    t,y,end=spec.name,spec.response_column,spec.target_end_column or DATE
    short=t.startswith("t1")
    matrices=designs(p,spec)
    params=tuned_params(t)
    ctrl=mode=="control"
    old=training_mask(p,"control")
    variants=CASES+(("plus",) if t.endswith("loo") else ())
    use={c:training_mask(p,c).to_numpy() for c in (("control",) if ctrl else variants)}
    paths=[native.base.OUTPUT/f"{t}.parquet",adapt.OUT/f"base/{t}.parquet",
           ind.ROOT/f"industry/base/{t}.csv" if short else ex.DEST/f"control/{t}.json"]
    incumbent=pd.read_parquet(paths[0])
    previous=pd.read_parquet(paths[1])
    logs,frames=[],[]
    for f in FOLDS:
        name=f["name"]
        i,j,k=ft.partitions(p,spec,dict(f,train_start="2013-01-01"))
        if not old[j].all() or not old[k].all():
            raise ValueError("Older observations outside training")
        test=ft.frame(p,spec,k,name)
        test["end_date"]=p.loc[k,end]
        tasks=[]
        for sec,a,b,c in [("pooled",i,j,k),*native.base.local_blocks(p,i,j,k,end)]:
            cache={}
            for case,mask in use.items():
                selected=a[mask[a]]
                extra=int((~old[selected]).sum())
                semis=int((~old[selected]&p.loc[selected,"sector"].eq(SEMI)).sum())
                for rule,(matrix,cols) in matrices.items():
                    if rule=="fixed" and name<"fold_06":
                        continue
                    setting=params[name][sec] if rule=="fixed" else None
                    key=(rule,len(selected),semis)
                    if key not in cache:
                        job=pool.submit(estimate,matrix,cols,y,short,selected,b,c,rule,setting)
                        cache[key]=(selected,job)
                    ix,task=cache[key]
                    if not ix.equals(selected):
                        raise ValueError("Nonidentical training subsets in cache")
                    meta=dict(target=t,fold=name,sector=sec,model=rule,history=case,inputs=len(cols),
                        train=len(ix),added=extra,semis_added=semis,valid=len(b),test=len(c),
                        first_train=p[DATE][ix].min(),last_label=p[end][ix].max(),
                        first_valid=p[DATE][b].min(),last_valid_label=p[end][b].max(),
                        first_test=p[DATE][c].min(),last_test_label=p[end][c].max())
                    tasks.append((case+"_"+rule,sec,c,task,meta))
        for label,sec,idx,task,meta in tasks:
            pred,settings=task.result()
            if sec=="pooled":
                test.loc[idx,label]=.75*pred
            else:
                test.loc[idx,label]+=.25*pred
            logs.append({**meta,**settings})
        frames.append(test)
        print(mode,t,name,len(test),flush=True)
    result=pd.concat(frames,ignore_index=True)
    log=pd.DataFrame(logs)
    if (result.duplicated(INDEX).any() or not (log.last_label<log.first_valid).all()
        or not (log.last_valid_label<log.first_test).all() or log.last_test_label.max()>END):
        raise ValueError("Incomplete or immature fit")
    pd.testing.assert_frame_equal(result[INDEX+LABELS],previous[INDEX+LABELS])
    recent=result.fold.ge("fold_06")
    for case in use:
        for tag in matrices:
            present=recent if tag=="fixed" else result.fold.notna()
            if not np.isfinite(result.loc[present,case+"_"+tag]).all():
                raise ValueError("Missing held-out forecast")
    if ctrl:
        local="separate_local" if short else "separate"
        expected=.75*incumbent.pooled+.25*incumbent[local]
        pd.testing.assert_frame_equal(result.loc[recent,INDEX].reset_index(drop=True),incumbent[INDEX])
        np.testing.assert_allclose(result.loc[recent,"control_fixed"],expected,atol=1e-10,rtol=0)
        np.testing.assert_allclose(result.control_native,previous.full,atol=1e-10,rtol=0)
        if not short:
            np.testing.assert_allclose(result.loc[recent,"control_fixed"],result.loc[recent,"control_native"],atol=1e-10,rtol=0)
    predpath=OUT/f"{mode}/{t}.parquet"
    logpath=ROOT/f"{mode}/{t}.csv"
    common.atomic_parquet(predpath,result)
    csv(logpath,log)
    return [*paths,predpath,logpath]


def run(mode,workers):
    files=list(SOURCES)
    if mode=="control":
        p=ft.load().drop(columns="bea_release_day")
    else:
        p=pd.read_parquet(PANEL)
        files.append(PANEL)
    ft.core.validate_panel_information_set(p)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for spec in sorted(ft.core.target_specs(),key=lambda x:x.name.startswith("t1")):
            files.extend(fit_target(p,spec,mode,pool))
    common.atomic_json(ROOT/f"{mode}/audit.json",dict(files={x.as_posix():common.sha256_file(x) for x in files}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["control","extended"])
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    with threadpool_limits(limits=1,user_api="blas"):
        run(args.mode,args.workers)
