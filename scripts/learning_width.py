"""Full-history native estimators on nested cyclic samples of two and four labels per industry."""
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import learning_native as native
from scripts.forecast_transfer import INDEX,LABELS,ROOT,common,core,csv,matrices,partitions,frame,load
from scripts.industry_forecasts import WINDOWS
from scripts.forecast_evidence import weights

DEST = ROOT/"learning/width"
SEED = 16421
KINDS = ["pooled","partial","separate"]


def orders(panel):
    rng = np.random.default_rng(SEED)
    names = panel[["sector","stock"]].drop_duplicates().sort_values(["sector","stock"])
    if len(names)!=30 or names.stock.nunique()!=30 or not names.groupby("sector").size().eq(6).all():
        raise ValueError("Unexpected stock panel")
    return {sec:rng.permutation(rows.stock.to_numpy()) for sec,rows in names.groupby("sector")}


def names_for(order,width,draw):
    return np.concatenate([np.roll(names,-draw)[:width] for names in order.values()])


def run_target(panel,spec,order,pool):
    t, label = spec.name,spec.response_column
    short = t.startswith("t1")
    end = spec.target_end_column or "forecast_date"
    data,rich,simple = matrices(panel,spec)["brief"]
    cols = rich if short else simple
    if t=="t2_loo":
        cols = list(spec.core_features)+["loo_rth_rc_d","loo_rth_rc_w","loo_rth_rc_m"]
        data[cols[-3:]] = core.correlation_to_fisher(panel[cols[-3:]])
        np.testing.assert_allclose(data[cols],data[simple],atol=1e-10,rtol=0)
    core.validate_feature_columns(cols)
    source = data[cols+[label]]
    logs,losses = [],[]
    for fold in native.base.FOLDS:
        key = fold["name"]
        if key not in WINDOWS:
            continue
        tr,va,te = partitions(panel,spec,fold)
        test = frame(panel,spec,te,key)
        for width in (2,4):
            error = pd.DataFrame(0.,index=te,columns=[m+"_"+k for m in KINDS for k in ("z","rho")])
            counts = pd.Series(0,index=te)
            for draw in range(6):
                names = names_for(order,width,draw)
                keep = panel.stock.isin(names)
                i,j,k = (idx[keep.loc[idx].to_numpy()] for idx in (tr,va,te))
                if len(k)*6!=width*len(te) or set(panel.stock.loc[k])!=set(names):
                    raise ValueError("Test stock support changed")
                blocks = [("pooled",i,j,k),*native.base.local_blocks(panel,i,j,k,end)]
                jobs = [(sec,a,b,c,pool.submit(native.estimate,source.loc[a],source.loc[b],
                          source.loc[c,cols],cols,label,short)) for sec,a,b,c in blocks]
                pred = pd.DataFrame(index=k,columns=["pooled","separate"],dtype=float)
                for sec,a,b,c,task in jobs:
                    forecast,meta = task.result()
                    pred.loc[c,"pooled" if sec=="pooled" else "separate"] = forecast
                    logs.append(dict(target=t,fold=key,width=width,draw=draw,sector=sec,
                            train=len(a),validation=len(b),test=len(c),last_train=panel[end].loc[a].max(),
                            first_validation=panel.forecast_date.loc[b].min(),last_validation=panel[end].loc[b].max(),
                            first_test=panel.forecast_date.loc[c].min(),**meta))
                if not np.isfinite(pred).all().all():
                    raise ValueError("Incomplete fits")
                pred["partial"] = .75*pred.pooled+.25*pred.separate
                counts.loc[k] += 1
                for scale,values,col in [("z",pred,LABELS[0]),("rho",np.tanh(pred),LABELS[1])]:
                    err = values.sub(test.loc[k,col],axis=0).pow(2).add_suffix("_"+scale)
                    error.loc[k,err.columns] += err.to_numpy()
            if not counts.eq(width).all():
                raise ValueError("Unequal repetition counts")
            losses.append(test.join(error/width).assign(width=width))
        print(t,key,flush=True)
    csv(DEST/f"{t}_fits.csv",logs)
    return pd.concat(losses,ignore_index=True)


def reference(t,d):
    path = native.OUTPUT/f"{t}.parquet"
    p = pd.read_parquet(path,filters=[("fold","in",list(WINDOWS))]).sort_values(INDEX).reset_index(drop=True)
    for w in (2,4):
        q = d[d.width.eq(w)].sort_values(INDEX).reset_index(drop=True)
        pd.testing.assert_frame_equal(q[INDEX+LABELS],p[INDEX+LABELS])
    out = p[INDEX+LABELS+["target"]].copy()
    out["width"] = 6
    for m,weight in zip(KINDS,(0,.25,1),strict=True):
        z = (1-weight)*p.pooled_all+weight*p.separate_all
        out[m+"_z"] = (z-p.actual_fisher_z)**2
        out[m+"_rho"] = (np.tanh(z)-p.actual_correlation)**2
    return pd.concat([d,out],ignore_index=True)


def gains(df):
    """Compare mean per-stock losses over a common chronological support."""
    n = df.target.iat[0]
    if df.duplicated([*INDEX,"width"]).any() or df.target.nunique()!=1:
        raise ValueError("Duplicated or mixed panel")
    rows = []
    sizes = tuple(df.groupby("fold").forecast_date.nunique())
    for col in [m+"_"+s for s in ["z","rho"] for m in KINDS]:
        x = df.pivot(index=INDEX,columns="width",values=col).sort_index()
        if list(x.columns)!=[2,4,6] or not np.isfinite(x).all().all():
            raise ValueError("Broken width support")
        days = x.groupby(level=["fold","forecast_date"]).sum()
        if not x.groupby(level="forecast_date").size().eq(30).all():
            raise ValueError("Coverage changed")
        draws = {k:weights(sizes,k)@days.to_numpy() for k in [10,20]}
        agg = days.groupby(level="fold").sum()
        for a,b in [(2,6),(2,4),(4,6)]:
            def ci(k):
                tests = draws[k]
                return np.percentile(100*(1-tests[:,x.columns.get_loc(b)]/tests[:,x.columns.get_loc(a)]),[2.5,97.5])
            lo,hi = ci(10)
            lo20,hi20 = ci(20)
            rows.append(dict(target=n,model=col.split("_")[0],scale=col.split("_")[1],
                             start=a,end=b,gain=100*(1-x[b].mean()/x[a].mean()),
                             mse_start=x[a].mean(),mse_end=x[b].mean(),
                             lo=lo,hi=hi,lo20=lo20,hi20=hi20,wins=(agg[b]<agg[a]).sum(),
                             **(100*(1-agg[b]/agg[a])).to_dict()))
    return pd.DataFrame(rows)


def score():
    order = pd.read_csv(DEST/"order.csv")
    sources = [DEST/"order.csv",native.ft.PATHS.panel,native.ft.hist.OUTPUT,native.ft.PROTOCOL]
    fit_index = pd.MultiIndex.from_product([list(WINDOWS),[2,4],range(6),["pooled",*order.columns]],
                                          names=["fold","width","draw","sector"])
    scores = []
    for spec in core.target_specs():
        t = spec.name
        path = DEST/f"{t}_losses.parquet"
        fit = DEST/f"{t}_fits.csv"
        sources.extend([path,fit,native.OUTPUT/f"{t}.parquet"])
        d = pd.read_parquet(path)
        log = pd.read_csv(fit)
        expected = 15030 if t.startswith("t1") else 14550
        if len(d)!=3*expected or not d.target.eq(t).all() or not log.target.eq(t).all():
            raise ValueError("Unexpected coverage")
        rows = log.set_index(fit_index.names)[["train","validation","test"]].sort_index()
        pd.testing.assert_index_equal(rows.index,fit_index.sort_values())
        by_sector = rows.drop("pooled",level="sector").groupby(level=["fold","width","draw"]).sum()
        pd.testing.assert_frame_equal(rows.xs("pooled",level="sector"),by_sector)
        if not ((log.last_train<log.first_validation)&(log.last_validation<log.first_test)).all():
            raise ValueError("Invalid outcome maturity")
        scores.append(gains(d))
    out = pd.concat(scores,ignore_index=True)
    csv(DEST/"scores.csv",out)
    common.atomic_json(DEST/"audit.json",dict(seed=SEED,files={p.as_posix():common.sha256_file(p) for p in sources}))
    print(out.query("scale=='z' and end==6")[["target","model","start","gain","lo","hi","wins"]].round(3).to_string(index=False))


def main():
    panel = load()
    order = orders(panel)
    csv(DEST/"order.csv",pd.DataFrame(order))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for spec in sorted(core.target_specs(),key=lambda s:s.name.startswith("t1")):
            raw = run_target(panel,spec,order,pool)
            d = reference(spec.name,raw)
            common.atomic_parquet(DEST/f"{spec.name}_losses.parquet",d)
            print(d.groupby("width")[[m+"_z" for m in KINDS]].mean(),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-only",action="store_true")
    with threadpool_limits(limits=1):
        if not parser.parse_args().score_only:
            main()
        score()
