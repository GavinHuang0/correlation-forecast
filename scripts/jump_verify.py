"""Reconcile the saved market and stock experiments against their upstream inputs."""
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.jump_models import OUTPUT, RESULTS, DATE, CUTOFFS, features, common
from scripts.jump_stocks import MODELS, INDEX, OUT


def verify():
    hashes = {}
    for name in ("calendar","news"):
        audit = common.load_json(RESULTS/name/"audit.json")
        hashes.update(audit["inputs"])
        hashes[(OUTPUT/f"{name}.parquet").as_posix()] = audit["output"]
    hashes.update(common.load_json(RESULTS/"response/audit.json")["files_sha256"])
    targets = common.load_json(RESULTS/"targets.json")
    hashes.update(targets["inputs"])
    hashes.update(targets["bars_sha256"])
    for filename, digest in hashes.items():
        if common.sha256_file(Path(filename))!=digest:
            raise ValueError(f"Changed upstream file {filename}")
    for record in ("models","stock_inputs"):
        for filename, digest in common.load_json(RESULTS/f"{record}.json").items():
            if common.sha256_file(Path(filename))!=digest:
                raise ValueError(f"Changed forecast {filename}")
            hashes[filename] = digest
    stats = pd.read_csv(RESULTS/"market_metrics.csv").set_index(["horizon","kind","model"])
    scores = pd.read_csv(RESULTS/"stock_scores.csv")
    current = scores[(scores["sample"]=="current")&(scores.reference=="reference")]
    current = current.set_index(["target","scale","model"])
    summary = dict(files_checked=len(hashes),market={},stock={})
    for h in (1,5):
        d = pd.read_parquet(OUTPUT/f"alarms{h}.parquet")
        sessions = pd.read_parquet(OUTPUT/"market1.parquet")[DATE]
        np.testing.assert_array_equal(sessions.iloc[d.session+h-1],d.end_date)
        np.testing.assert_array_equal(sessions.iloc[d.session],d[DATE])
        for kind in [*CUTOFFS,"tail","mean"]:
            label = d.actual
            if kind!="mean":
                move = d.cross_actual-d.cross_prior if kind=="cross" else d.actual-d.prior5
                label = move.ge(CUTOFFS.get(kind,.15)).astype(int)
            for model in features(h):
                pred = d[kind+"_"+model]
                observed = stats.loc[(h,kind,model)]
                np.testing.assert_allclose(((pred-label)**2).mean(),observed.loss,atol=1e-10,rtol=0)
                if kind!="mean":
                    if not pred.between(0,1).all() or observed.hits!=label[pred>=.2].sum():
                        raise ValueError("Invalid alert totals")
        summary["market"][str(h)] = dict(dates=len(d),events=int(d.jump_event.sum()),models=len(features(h)))
        for suffix in ("etf","loo"):
            target = ("t1_" if h==1 else "t2_")+suffix
            p = pd.read_parquet(OUTPUT/f"stocks/{target}.parquet").set_index(INDEX).sort_index()
            src = pd.read_parquet(OUT/f"residuals/{target}.parquet")
            src = src[src.fold.gt("fold_09")].set_index(INDEX).sort_index()
            pd.testing.assert_index_equal(p.index,src.index)
            for column in ("end_date","extended","actual_fisher_z","actual_correlation"):
                pd.testing.assert_series_equal(p[column],src[column])
            ref = src["baseline" if target=="t1_etf" else "repeated_combined"]
            np.testing.assert_array_equal(p.reference,ref)
            np.testing.assert_array_equal(p.loc[p.extended,MODELS],
                     np.broadcast_to(src.baseline[src.extended].to_numpy()[:,None],(int(p.extended.sum()),len(MODELS))))
            for scale, actual in [("z",src.actual_fisher_z),("rho",src.actual_correlation)]:
                preds = p[["reference",*MODELS]]
                if scale=="rho":
                    preds = np.tanh(preds)
                loss = preds.sub(actual,axis=0).pow(2).mean()
                for model in MODELS:
                    gain = 100*(1-loss[model]/loss.reference)
                    np.testing.assert_allclose(gain,current.loc[(target,scale,model),"gain"],atol=1e-9,rtol=0)
            summary["stock"][target] = dict(rows=len(p),protected=int(p.extended.sum()),models=len(MODELS))
    common.atomic_json(RESULTS/"verified.json",summary)
    print(summary)


if __name__=="__main__":
    verify()
