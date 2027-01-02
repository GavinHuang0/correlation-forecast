"""Paired industry comparisons on the frozen forecast scorecard dates."""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_evidence as ev
from scripts.industry_forecasts import TARGETS, DEST, DATA, WINDOWS, DATE, common, csv

PRIMARY = [("partial","pooled"),("separate","pooled")]
RIDGE = [("ridge_partial","ridge_pooled"),("ridge_separate","ridge_pooled")]
CHOICE = [("choose_global","pooled"),("choose_sector","pooled"),("choose_sector","choose_global")]


def groups(target):
    checks = [("half","pooled"),("separate_fixed","pooled"),("separate","separate_fixed")]
    if target.startswith("t1"):
        checks += [("separate_local","pooled"),("partial_local","pooled")]
    families = {"main":PRIMARY,"ridge":RIDGE,
                "vs_separate":[("partial","separate"),("ridge_partial","ridge_separate")],
                "tuning":checks,"vs_current":[(f"ridge_{m}","pooled") for m in ("pooled","partial","separate")]}
    out = dict(**families,selection=CHOICE,vs_registered=[(m,"registered") for m in ("pooled","partial","separate")])
    for stage in ("raw","cal"):
        for family,pairs in families.items():
            out[stage+"_"+family] = [(stage+"_"+a,stage+"_"+b) for a,b in pairs]
    return out


def segments(p):
    for s in sorted(p.sector.unique()):
        yield "sector",s,p.sector.eq(s)
        yield "omit_sector",s,p.sector.ne(s)
    yield "all","all",p.fold.isin(WINDOWS)
    for s in (True,False):
        yield "earnings","protected" if s else "ordinary",p.extended.eq(s)
        yield "market","jump" if s else "nonjump",p.jump.eq(s)
    yield "omit","2025H1",p.fold.ne("fold_11")
    april = pd.Timestamp("2025-04-07")
    yield "omit","April7",~(p[DATE].le(april)&p.end_date.ge(april))
    if p.target.iat[0].startswith("t2"):
        for i in range(5):
            yield "phase",str(i),p.session.mod(5).eq(i)


def subgroup(p, comparisons):
    """Keep each target's time grid intact when scoring subgroups."""
    names = sorted({k for pair in comparisons for k in pair})
    m,r = zip(*comparisons)
    idx = pd.Index(names)
    a,b = idx.get_indexer(m),idx.get_indexer(r)
    rows = []
    for scale in ("z","rho"):
        err = (p[names].sub(p.actual_fisher_z,axis=0) if scale=="z"
               else np.tanh(p[names]).sub(p.actual_correlation,axis=0))
        for group,label,mask in segments(p):
            sub = err[mask]
            loss = sub.pow(2).mean().to_numpy()
            by_stock = sub.pow(2).groupby(p.loc[mask,"stock"]).sum().to_numpy()
            by_fold = sub.pow(2).groupby(p.loc[mask,"fold"]).sum().to_numpy()
            rows.append(pd.DataFrame(dict(target=p.target.iloc[0],scale=scale,group=group,value=label,
                rows=mask.sum(),dates=p.loc[mask,DATE].nunique(),model=m,reference=r,
                gain=100*(1-loss[a]/loss[b]),bias=sub.mean().to_numpy()[a],ref_bias=sub.mean().to_numpy()[b],
                wins=(by_fold[:,a]<by_fold[:,b]-1e-10).sum(0),folds=len(by_fold),
                stocks_better=(by_stock[:,a]<by_stock[:,b]-1e-10).sum(0),stocks=len(by_stock),
                mse=loss[a],ref_mse=loss[b])))
    return pd.concat(rows,ignore_index=True)


def bands(p):
    # All five industries move together in each draw. A family covers both
    # comparisons in all industries of this target. Separate overall bands
    # apply a Bonferroni adjustment across both arms and all four targets.
    rows = []
    sizes = tuple(p.groupby("fold")[DATE].nunique())
    boot = ev.weights(sizes)
    for label, pairs in [("main",PRIMARY),("ridge",RIDGE)]:
        for aggregate in (True,False):
            num,den,meta = [],[],[]
            for sector in (["all"] if aggregate else sorted(p.sector.unique())):
                d = p if aggregate else p[p.sector.eq(sector)]
                for model,ref in pairs:
                    loss = d[[model,ref]].sub(d.actual_fisher_z,axis=0).pow(2).groupby(d[DATE]).sum()
                    num.append(loss[model].to_numpy())
                    den.append(loss[ref].to_numpy())
                    meta.append(dict(target=p.target.iat[0],family=label,sector=sector,model=model,reference=ref))
            n,b = np.column_stack(num),np.column_stack(den)
            point = 100*(1-n.sum(0)/b.sum(0))
            samples = 100*(1-(boot@n)/(boot@b))
            lo,hi = np.quantile(samples,[.025,.975],axis=0)
            if aggregate:
                sl,sh = np.quantile(samples,[.025/8,1-.025/8],axis=0)
            else:
                sl,sh = ev.simultaneous(point,samples)
            rows.append(pd.DataFrame(meta).assign(gain=point,lo=lo,hi=hi,adjusted_lo=sl,adjusted_hi=sh))
    return pd.concat(rows,ignore_index=True)


def run():
    summaries,metrics,details,intervals = [],[],[],[]
    audit = common.load_json(DEST/"replay.json")
    for target in TARGETS:
        path = DATA/f"{target}.parquet"
        if common.sha256_file(path)!=audit["sha256"][path.as_posix()]:
            raise ValueError("Forecast hash changed")
        p = pd.read_parquet(path)
        if (tuple(p.fold.unique())!=tuple(WINDOWS) or not p.groupby(DATE).stock.nunique().eq(30).all()
            or not p.groupby([DATE,"sector"]).stock.nunique().eq(6).all() or p.end_date.max()>pd.Timestamp("2026-06-30")
            or not p[DATE].is_monotonic_increasing):
            raise ValueError("Unexpected forecast calendar")
        pairs = groups(target)
        sc,me = ev.evaluate(p,pairs)
        summaries.append(sc)
        metrics.append(me)
        compare = [item for g in ("main","ridge","vs_current","tuning","selection","raw_main","raw_ridge")
                   for item in pairs[g]]
        details.append(subgroup(p,compare))
        intervals.append(bands(p))
    scores = pd.concat(summaries,ignore_index=True)
    sub = pd.concat(details,ignore_index=True)
    checks = pd.concat(intervals,ignore_index=True)
    for frame,filter_col in [(sub,"group"),(checks,"sector")]:
        cols = ["target","model","reference"]
        d = frame[frame[filter_col].eq("all")]
        if "scale" in d:
            d = d[d.scale.eq("z")]
        expected = scores[scores.scale.eq("z")].set_index(cols).gain
        np.testing.assert_allclose(d.gain,expected.reindex(pd.MultiIndex.from_frame(d[cols])),atol=1e-9)
    csv(DEST/"scores.csv",scores)
    csv(DEST/"metrics.csv",pd.concat(metrics,ignore_index=True))
    csv(DEST/"segments.csv",sub)
    csv(DEST/"intervals.csv",checks)
    print(scores.loc[scores.scale.eq("z") & scores.family.isin(["main","ridge","selection"]),
              ["target","model","reference","gain","lo","hi","wins"]].round(3).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
