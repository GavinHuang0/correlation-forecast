"""1C: cross the available labelled histories and training universes on 1A ridge."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import expansion_fit as ex, expansion_sensitivity as sens
from scripts import forecast_evidence as ev, learning_evidence as learn, learning_grid as grid
from scripts.forecast_transfer import INDEX, LABELS, OUT, ROOT, common, csv
from scripts.industry_forecasts import WINDOWS

DEST = ROOT/"weighting/history/grid"
DATA = OUT/"weighting/history/grid"
FITTED = ("6","8a","8b","10")
WIDTHS = ("6","8","8a","8b","10")
AGES = grid.AGE
MODELS = grid.MODELS
SCALES = ("z","rho")


def samples():
    """Same six controls, complementary subsets of two additions, all four additions."""
    groups = ex.designs()
    names = sens.samples()[0]
    masks = np.stack([names.isin(groups[w]) for w in FITTED])
    counts = masks.reshape(4,5,10).sum(axis=2)
    if not np.array_equal(counts, np.tile([[6],[8],[8],[10]],(1,5))):
        raise ValueError("Wrong width within sector")
    if not (np.array_equal(masks[1]&masks[2],masks[0])
            and np.array_equal(masks[1]|masks[2],masks[3])):
        raise ValueError("Non-complementary additions")
    return names,masks


def paired_losses(pred,z,rho):
    """Average losses after the non-linear transform, separately for each scale."""
    for scale,err in (("z",pred-z),("rho",np.tanh(pred)-rho)):
        loss = dict(zip(FITTED,err**2,strict=True))
        loss["8"] = (loss["8a"]+loss["8b"])/2
        yield scale,loss


def fit_target(panel,spec,names,masks):
    d,_,cols = ex.ft.matrices(panel,spec)["brief"]
    ex.ft.core.validate_feature_columns(cols)
    ids = names.get_indexer(panel.stock)
    if len(cols)!=25 or (ids<0).any():
        raise ValueError("Unexpected panel or features")
    x = d[cols].to_numpy(float)
    z = d[spec.response_column].to_numpy(float)
    rho = d[spec.correlation_column].to_numpy(float)
    dates = panel.forecast_date
    ends = panel[spec.target_end_column or "forecast_date"]
    original = panel.stock.isin(names[masks[0]])
    parts,logs = [],[]
    for fold in ex.base.FOLDS:
        key = fold["name"]
        if key not in WINDOWS:
            continue
        tr,va,te = ex.blocks(panel,spec,fold,original)
        frame = ex.ft.frame(panel,spec,te,key).reset_index(drop=True)
        frame["end_date"] = ends.loc[te].to_numpy()
        if not (original.loc[te].all() and frame.groupby("forecast_date").stock.nunique().eq(30).all()):
            raise ValueError("Changed evaluation companies")
        output = {}
        for age in AGES:
            idx,wanted,clipped = ex.native.clip(dates,tr,va,fold,age if age=="all" else int(age))
            if clipped or not (ends.loc[idx].max()<dates.loc[va].min()<=ends.loc[va].max()<dates.loc[te].min()):
                raise ValueError("Clipped or overlapping evaluation window")
            preds = sens.ridge(x,z,ids,idx.to_numpy(),va.to_numpy(),te.to_numpy(),masks)
            for m,pred in preds.items():
                for scale,loss in paired_losses(pred,z[te],rho[te]):
                    for w,sq in loss.items():
                        output[f"{scale}_{m}_{age}_{w}"] = sq
            for w,mask in zip(FITTED,masks,strict=True):
                a,b = idx[mask[ids[idx]]],va[mask[ids[va]]]
                if not (panel.stock.loc[a].nunique()==panel.stock.loc[b].nunique()==mask.sum()):
                    raise ValueError("An industry member is absent in a fitting half")
                logs.append(dict(target=spec.name,fold=key,years=age,width=w,
                    requested=wanted,first_train=dates.loc[a].min(),last_train_label=ends.loc[a].max(),
                    first_validation=dates.loc[b].min(),last_validation_label=ends.loc[b].max(),
                    first_test=dates.loc[te].min(),last_test_label=ends.loc[te].max(),
                    train=len(a),validation=len(b),test=len(te),stocks=int(mask.sum())))
        parts.append(pd.concat([frame,pd.DataFrame(output)],axis=1))
    result = pd.concat(parts,ignore_index=True).sort_values(INDEX).reset_index(drop=True)
    return result,logs


def check_controls(t,d):
    """1A comparison at the individual stock-date level in both scales and all lengths."""
    keys = [*INDEX,*LABELS,"end_date"]
    columns = [f"{s}_in_{m}_{age}_6" for s in SCALES for m in MODELS for age in AGES]
    old = pd.read_parquet(grid.DATA/f"grid/{t}.parquet",columns=keys+columns)
    prev = pd.read_parquet(ex.DATA/f"final/{t}.parquet",columns=keys+["jump","extended","session"])
    for frame in (old,prev):
        frame.sort_values(INDEX,inplace=True,ignore_index=True)
        pd.testing.assert_frame_equal(d[keys],frame[keys],check_dtype=False,rtol=0,atol=1e-12)
    expected = 501 if t.startswith("t1") else 485
    if (d.duplicated(INDEX).any() or len(d)!=30*expected
            or not d.groupby("forecast_date").size().eq(30).all()
            or d.end_date.max()>pd.Timestamp("2026-06-30")):
        raise ValueError("Unexpected sample")
    control = d[[c.replace("_in_","_") for c in columns]].to_numpy()
    reference = old[columns].to_numpy()
    np.testing.assert_allclose(control,reference,rtol=0,atol=1e-9)
    return d.join(prev[["jump","extended","session"]]),float(np.max(np.abs(control-reference)))


def comparisons():
    for m in MODELS:
        for age in AGES:
            for w in WIDTHS[1:]:
                kind = "width" if w in ("8","10") else "composition"
                yield kind,m,age,w,age,"6"
            yield "increment",m,age,"10",age,"8"
        for w in ("6","8","10"):
            for age in AGES[:-1]:
                yield "history",m,"all",w,age,w
                yield "joint",m,age,w,"all","6"


def gain(v,num,den):
    return 100*(1-v[...,num]/v[...,den])


def contrasts(summary,draws,draws20):
    """How much more does width help at each short window than at all history?"""
    short = summary[(summary.family=="width") & (summary.years!="all")]
    long = summary[(summary.family=="width") & (summary.years=="all")]
    lookup = {(r.model,r.width):i for i,r in long.iterrows()}
    a = short.index.to_numpy()
    b = np.array([lookup[key] for key in zip(short.model,short.width)])
    estimates = summary.gain.to_numpy()
    out = short[["target","scale","model","years","width"]].copy()
    out["width_gain"] = estimates[a]
    out["all_width_gain"] = estimates[b]
    out["difference_pp"] = estimates[a]-estimates[b]
    for suffix,samples in (("",draws),("20",draws20)):
        out["lo"+suffix],out["hi"+suffix] = np.quantile(samples[:,a]-samples[:,b],[.025,.975],axis=0)
    return out


def evidence(d,scale,weights):
    t = d.target.iat[0]
    labels = [(m,age,w) for m in MODELS for age in AGES for w in WIDTHS]
    cols = [f"{scale}_{m}_{age}_{w}" for m,age,w in labels]
    loss = d[cols]
    if not np.isfinite(loss).all().all() or (loss<0).any().any():
        raise ValueError("Invalid losses")
    daily = loss.groupby([d.fold,d.forecast_date]).mean()
    half = daily.groupby(level=0).sum()
    x = daily.to_numpy()
    summary = pd.DataFrame(comparisons(),columns=["family","model","years","width","ref_years","ref_width"])
    summary["target"],summary["scale"] = t,scale
    index = {key:i for i,key in enumerate(labels)}
    a = np.array([index[(r.model,r.years,r.width)] for r in summary.itertuples()])
    b = np.array([index[(r.model,r.ref_years,r.ref_width)] for r in summary.itertuples()])
    scores = x.mean(0)
    summary["mse"],summary["reference_mse"] = scores[a],scores[b]
    summary["gain"] = gain(scores,a,b)
    boot,boot20 = (gain(w@x,a,b) for w in weights)
    for suffix,samples in (("",boot),("20",boot20)):
        summary["lo"+suffix],summary["hi"+suffix] = np.quantile(samples,[.025,.975],axis=0)
    fold_gain = gain(half.to_numpy(),a,b)
    summary["wins"] = (fold_gain>1e-9).sum(0)
    for key,values in zip(half.index,fold_gain,strict=True):
        summary[key] = values
    summary["sim_lo"],summary["sim_hi"] = np.nan,np.nan
    for family,col in (("width","years"),("history","width")):
        for ids in summary[summary.family==family].groupby(["model",col]).groups.values():
            lo,hi = ev.simultaneous(summary.loc[ids,"gain"].to_numpy(),boot[:,ids])
            summary.loc[ids,"sim_lo"],summary.loc[ids,"sim_hi"] = lo,hi
    interaction = contrasts(summary,boot,boot20)
    segments = []
    rows = pd.DataFrame(labels,columns=["model","years","width"])
    reference = np.array([index[(m,"all","6")] for m,age,w in labels])
    width_ref = np.array([index[(m,age,"6")] for m,age,w in labels])
    for label,keep in learn.segments(d):
        values = loss.loc[keep].mean().to_numpy()
        segments.append(rows.assign(target=t,scale=scale,segment=label,rows=int(keep.sum()),
            dates=d.loc[keep,"forecast_date"].nunique(),mse=values,rmse=np.sqrt(values),
            gain_vs_all6=100*(1-values/values[reference]),
            gain_vs_six_same_history=100*(1-values/values[width_ref])))
    return summary,interaction,pd.concat(segments,ignore_index=True)


def compare_to_1b(scores,prior):
    """1B.1 only saved its relative gains and intervals. Their denominator is verified above."""
    actual = scores[(scores.family=="width") & (scores.width=="10") & (scores.years=="all")]
    old = prior[(prior["sample"]=="all") & (prior.width==10)]
    keys,cols = ["target","scale","model"],["gain","lo","hi"]
    actual = actual.set_index(keys)[cols].sort_index()
    old = old.set_index(keys)[cols].sort_index()
    pd.testing.assert_index_equal(actual.index,old.index)
    if len(actual)!=24:
        raise ValueError("Incomplete 1B.1 comparisons")
    np.testing.assert_allclose(actual,old,rtol=0,atol=1e-8)
    return float((actual-old).abs().max().max())


def main():
    p = ex.panel()
    names,masks = samples()
    prior = sens.DEST/"scores.csv"
    files = [ex.CORE,ex.CONTEXT,ex.CONFIG,ex.ft.PATHS.panel,ex.ft.hist.OUTPUT,
             ex.ft.PROTOCOL,prior,Path(__file__).resolve().relative_to(Path.cwd().resolve()),
             Path("scripts/learning_grid.py"),Path("scripts/expansion_sensitivity.py"),
             Path("scripts/expansion_fit.py"),Path("scripts/learning_evidence.py")]
    parts = {"scores":[],"interactions":[],"segments":[]}
    logs,checks = [],{}
    for spec in ex.ft.core.target_specs():
        t = spec.name
        d,records = fit_target(p,spec,names,masks)
        d,diff = check_controls(t,d)
        sizes = tuple(d.groupby("fold").forecast_date.nunique())
        weights = (ev.weights(sizes),ev.weights(sizes,20))
        for scale in SCALES:
            for name,frame in zip(parts,evidence(d,scale,weights),strict=True):
                parts[name].append(frame)
        path = DATA/f"{t}.parquet"
        common.atomic_parquet(path,d)
        files.extend([path,grid.DATA/f"grid/{t}.parquet",ex.DATA/f"final/{t}.parquet"])
        checks[t] = dict(rows=len(d),dates=sum(sizes),jumps=int(d.loc[d.jump,"forecast_date"].nunique()),
                         max_error_1A=diff)
        print(t,checks[t],flush=True)
        logs.extend(records)
    results = {k:pd.concat(v,ignore_index=True) for k,v in parts.items()}
    scores = results["scores"]
    error = compare_to_1b(scores,pd.read_csv(prior))
    results["grid"] = results["segments"].query("segment=='all'").copy()
    results["fits"] = pd.DataFrame(logs)
    for name,frame in results.items():
        filename = DEST/(name+".csv")
        csv(filename,frame)
        files.append(filename)
    common.atomic_json(DEST/"audit.json",dict(checks=checks,max_difference_1B1=error,
                  files={p.as_posix():common.sha256_file(p) for p in files}))
    print(scores.query("family=='width' and scale=='z' and model=='partial' and width=='10'").pivot(
          index="target",columns="years",values="gain").round(3).to_string())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
