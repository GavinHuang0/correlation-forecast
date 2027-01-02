"""Matched forecast losses, uncertainty, and diagnostics for experiments 1B.2 through 1C."""
import argparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import industry_forecasts as ind, forecast_evidence as ev, expansion_evidence as ee
from scripts.weight_fit import DATA, DEST, CASES, GRID, MODELS, FIXED, SIM, ex, common,csv,col

AGES = ("2","5","all")


def pairs(mode):
    for m in MODELS:
        zero = col(m,"w0")
        if mode=="uniform":
            for tag in CASES[1:]:
                group = "weight" if tag in GRID else "fixed" if tag in FIXED else "selection"
                yield group,col(m,tag),zero
                if tag in GRID and tag!="w100":
                    yield "vs_full",col(m,tag),col(m,"w100")
                if m=="partial":
                    yield "incumbent",col(m,tag),"tuned"
                if tag in GRID:
                    yield "retune",col(m,tag),col(m,"fix"+tag[1:])
        elif mode=="similarity":
            for tag in SIM:
                for group,benchmark in (("similarity",zero),("matched_weight",col(m,"w50")),
                                         ("eight",col(m,"eight")),("full",col(m,"w100"))):
                    yield group,col(m,tag),benchmark
                if m=="partial":
                    yield "incumbent",col(m,tag),"tuned"
        else:
            for age in AGES:
                for width in ("6","8","10"):
                    key = col(m,width+"y"+age)
                    if width!="6":
                        yield "width",key,col(m,"6y"+age)
                    if age!="all":
                        yield "history",col(m,width+"yall"),key
                    if width!="6" or age!="all":
                        yield "benchmark",key,col(m,"6yall")
    if mode!="history":
        for r in (tuple(GRID)+("chosen",) if mode=="uniform" else SIM):
            for other in ("pooled","separate"):
                yield "pooling",col("partial",r),col(other,r)


def load(mode,t,files):
    def checked(path):
        files[path.as_posix()] = common.sha256_file(path)
        return pd.read_parquet(path).sort_values(ex.ft.INDEX).reset_index(drop=True)
    q = checked(DATA/mode/f"final/{t}.parquet")
    old = checked(ex.DATA/f"final/{t}.parquet")
    industry = checked(ind.DATA/f"{t}.parquet")
    keys = ind.META+["jump","session"]
    for frame in (old,industry):
        pd.testing.assert_frame_equal(q[keys],frame[keys])
    if q.duplicated(ex.ft.INDEX).any() or not q.groupby("forecast_date").stock.nunique().eq(30).all():
        raise ValueError("Wrong evaluation rows")
    sources = {}
    for prefix,raw in (("",""),("base_","raw_")):
        tag = "partial_local" if t.startswith("t1") else "partial"
        sources[prefix+"tuned"] = industry[raw+tag]
    if mode=="similarity":
        prior = checked(DATA/f"uniform/final/{t}.parquet")
        pd.testing.assert_frame_equal(q[keys],prior[keys])
        for m in MODELS:
            for prefix in ("","base_"):
                for r in ["w0","w50","w100"]:
                    k = prefix+col(m,r)
                    sources[k] = prior[k]
                for tag in ["8a","8b"]:
                    sources[prefix+col(m,tag)] = old[prefix+col(m,tag)]
    if mode=="history":
        h = checked(ex.ft.OUT/f"learning/final/{t}.parquet")
        pd.testing.assert_frame_equal(q[keys],h[keys])
        for m in MODELS:
            for prefix in ("","base_"):
                for age in AGES:
                    sources[prefix+col(m,"6y"+age)] = h[prefix+col(m,age)]
                for width in ("8a","8b","10"):
                    sources[prefix+col(m,width+"yall")] = old[prefix+col(m,width)]
    result = q.join(pd.DataFrame(sources))
    return result


def losses(q,mode,stage,scale):
    tags = CASES if mode=="uniform" else (SIM+("w0","w50","w100","8a","8b") if mode=="similarity"
                  else tuple(w+"y"+y for w in ("6","8a","8b","10") for y in AGES))
    names = [col(m,r) for m in MODELS for r in tags] + ["tuned"]
    prefix = "base_" if stage=="base" else ""
    preds = q[[prefix+k for k in names]].set_axis(names,axis=1)
    err = (preds.sub(q.actual_fisher_z,axis=0) if scale=="z" else
           np.tanh(preds).sub(q.actual_correlation,axis=0))
    if not np.isfinite(err).all().all():
        raise ValueError("Missing predictions")
    sq,absolute = err**2,err.abs()
    for loss in (sq,err,absolute):
        for m in MODELS:
            if mode=="similarity":
                loss[col(m,"eight")] = (loss[col(m,"8a")]+loss[col(m,"8b")])*.5
            if mode=="history":
                for y in AGES:
                    loss[col(m,"8y"+y)] = (loss[col(m,"8ay"+y)]+loss[col(m,"8by"+y)])*.5
    summary = pd.DataFrame(dict(mse=sq.mean(),rmse=np.sqrt(sq.mean()),mae=absolute.mean(),
                                bias=err.mean())).rename_axis("model").reset_index()
    return sq,summary


def evaluate(q,loss,mode,short,long):
    family,m,r = zip(*pairs(mode))
    a,b = loss.columns.get_indexer(m),loss.columns.get_indexer(r)
    if min(a.min(),b.min())<0:
        raise ValueError("Unmatched reference")
    def gain(x):
        return 100*(1-x[...,a]/x[...,b])
    daily = loss.groupby([q.fold,q.forecast_date]).sum()
    halves = daily.groupby(level=0).sum()
    fold_gain = gain(halves.to_numpy())
    values = loss.mean().to_numpy()
    draws = gain(short@daily.to_numpy())
    lo,hi = np.percentile(draws,[2.5,97.5],axis=0)
    lo20,hi20 = np.percentile(gain(long@daily.to_numpy()),[2.5,97.5],axis=0)
    score = pd.DataFrame(dict(family=family,model=m,reference=r,gain=gain(values),
        lo=lo,hi=hi,lo20=lo20,hi20=hi20,wins=(fold_gain>1e-9).sum(0),
        stocks=(gain(loss.groupby(q.stock).sum().to_numpy())>1e-9).sum(0),
        industries=(gain(loss.groupby(q.sector).sum().to_numpy())>1e-9).sum(0),
        **dict(zip(halves.index,fold_gain))))
    # Joint within each model and target for rules sharing the same comparison family.
    key = score.model.str.split("_").str[0]
    for _,idx in score.groupby(["family",key]).groups.items():
        sl,sh = ev.simultaneous(score.loc[idx,"gain"].to_numpy(),draws[:,idx])
        score.loc[idx,"sim_lo"] = sl
        score.loc[idx,"sim_hi"] = sh
    parts = []
    for group,label,mask in ee.segments(q):
        if not mask.any():
            continue
        x = loss.loc[mask].mean().to_numpy()
        parts.append(pd.DataFrame(dict(group=group,value=label,rows=int(mask.sum()),
               dates=q.forecast_date[mask].nunique(),model=loss.columns,mse=x)))
    return score,pd.concat(parts,ignore_index=True)


def run(mode):
    dest = DEST/mode/"evidence"
    records = {"scores":[], "metrics":[], "segments":[]}
    files,checks = {},{}
    for t in ind.TARGETS:
        q = load(mode,t,files)
        counts = tuple(q.groupby("fold").forecast_date.nunique())
        short,long = ev.weights(counts),ev.weights(counts,20)
        for stage in ("base","final"):
            for scale in ("z","rho"):
                loss,stats = losses(q,mode,stage,scale)
                if stage=="final" and not np.allclose(np.ptp(loss[q.extended].to_numpy(),axis=1),0,atol=1e-12):
                    raise ValueError("Earnings protection")
                scores,segments = evaluate(q,loss,mode,short,long)
                for name,frame in (("scores",scores),("metrics",stats),("segments",segments)):
                    records[name].append(frame.assign(target=t,stage=stage,scale=scale))
        checks[t] = dict(rows=len(q),dates=sum(counts),protected=int(q.extended.sum()))
    for name,frames in records.items():
        table = pd.concat(frames,ignore_index=True)
        csv(dest/f"{name}.csv",table)
        if name=="scores":
            family = dict(uniform=["weight","selection"],similarity=["similarity","matched_weight"],
                          history=["width","history"])[mode]
            main = table[table.model.str.startswith("partial_")&table.family.isin(family)
                         &table.stage.eq("final")&table.scale.eq("z")]
            print(main[["target","model","reference","gain","lo","hi","wins"]].round(3).to_string(index=False))
    common.atomic_json(dest/"audit.json",dict(files=files,checks=checks))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["uniform","similarity","history"])
    with threadpool_limits(limits=1):
        run(parser.parse_args().mode)
