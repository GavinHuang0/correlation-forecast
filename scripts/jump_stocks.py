"""Common shifts on earlier research forecasts with the existing protection mask."""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_evidence as ev
from scripts.forecast_transfer import INDEX, LABELS, OUT, ROOT, common, csv
from scripts.jump_models import OUTPUT, RESULTS, DATE, PRICE, PRE, features, panel, split, design, ridge
from scripts.jump_evidence import samples

ABSOLUTE = ["price","calendar","reaction","control","macro","news","full","stale","releases","scaled_all"]
INCREMENT = {"add_calendar":("calendar","price"),"add_pre":("pre","price"),
             "add_move":("reaction","pre"),"add_reaction":("reaction","price"),
             "add_releases":("releases","reaction"),"add_macro":("macro","control"),
             "add_news":("news","control"),"add_full":("full","control"),
             "add_scaled":("scaled_all","releases"),"add_stale":("stale","control"),
             "add_flan":("flan","route")}
FLAGS = {"on_gap":"warn_gap","on_joint":"warn_joint","on_fed":"sched_fed"}
PARTS = {"overnight":PRE[:2],"spy":PRE[2:3],"stocks":PRE[3:5],"count":PRE[-1:]}
CHECK = {"only_"+k:cols for k,cols in PARTS.items()}
CHECK.update({"drop_"+k:[c for c in PRE if c not in cols] for k,cols in PARTS.items()})
CHECK["old_pre"] = ["old_"+c for c in PRE]
CHECK["signed"] = ["spy_overnight"]
CHECK["absolute"] = ["abs_overnight"]
GATES = {f"gate_{k}_{m}":(k,m) for k in ("price","full") for m in ("macro","news","full")}
MODELS = (ABSOLUTE+list(INCREMENT)+list(FLAGS)+list(CHECK)+list(GATES)
          +["pre_"+g for g in GATES])
KEYS = [*INDEX,"target","end_date","extended",*LABELS]


def shifts(d,h):
    selected = set(ABSOLUTE).union(*INCREMENT.values())
    blocks = []
    for f in sorted(d.fold.unique())[1:]:
        i,j = split(d,f)
        tr, te = d[i & d.residual.notna()], d[j]
        y = tr.residual.to_numpy()
        fit = {}
        for name, cols in features(h).items():
            if name in selected:
                x, v = design(tr,te,cols)
                fit[name] = ridge(x,y,v,penalty=1.)[1]
        out = te[[DATE,"session","jump_event"]].copy()
        for name in ABSOLUTE:
            out[name] = fit[name]
        for name, (a,b) in INCREMENT.items():
            out[name] = fit[a]-fit[b]
        for name, cols in CHECK.items():
            x,v = design(tr,te,PRICE+cols)
            out[name] = ridge(x,y,v,penalty=1.)[1]-fit["price"]
        for name, field in FLAGS.items():
            prev = tr.loc[tr[field].astype(bool),"residual"]
            out[name] = te[field].astype(float)*max(0.,prev.sum()/(len(prev)+20))
        for name,(key,source) in GATES.items():
            out[name] = te["alert_"+key]*out["add_"+source]
            out["pre_"+name] = out.add_pre+out[name]
        blocks.append(out)
    return pd.concat(blocks,ignore_index=True)


def apply_protected(block,moves):
    p = block.merge(moves,on=DATE,how="inner",validate="m:1")
    p[MODELS] = p[MODELS].mask(p.extended,0,axis=0).add(p.reference,axis=0)
    if not p.loc[p.extended,MODELS].eq(p.loc[p.extended,"reference"],axis=0).all().all():
        raise ValueError("Changed protected rows")
    return p


def correct(source,dates,h,col):
    p = source[KEYS].copy()
    p["reference"] = source[col]
    if p.duplicated(INDEX).any() or not p.groupby(DATE).stock.nunique().eq(30).all():
        raise ValueError("Unexpected panel")
    check = p[[DATE,"end_date","fold"]].drop_duplicates().sort_values(DATE)
    if (not np.array_equal(check[[DATE,"end_date"]],dates[[DATE,"end_date"]])
            or not np.array_equal(check.fold.str[-2:].astype(int),dates.fold)):
        raise ValueError("Inconsistent forecast windows")
    resid = (p.actual_fisher_z-p.reference).where(~p.extended).groupby(p[DATE]).mean()
    d = dates.copy()
    d["residual"] = d[DATE].map(resid)
    d["jump_event"] = d.change.ge(.15).astype(int)
    moves = shifts(d,h)
    z = apply_protected(p,moves)
    if len(z)!=30*len(d[d.fold.gt(9)]) or not np.isfinite(z[MODELS]).all().all():
        raise ValueError("Missing forecasts")
    return z


def detail(p,h,label):
    d = p.copy()
    d["fold"] = p.fold.str[-2:].astype(int)
    rows = []
    masks = samples(d,h)
    masks["protected"] = d.extended
    masks["ordinary"] = ~d.extended
    masks["omit_2025H1_jumps"] = masks["jumps"] & masks["omit_2025H1"]
    masks["down_one_sigma"] = d.spy_overnight.le(-1)
    masks["up_one_sigma"] = d.spy_overnight.ge(1)
    masks["small_gap"] = d.spy_overnight.abs().lt(1)
    masks["major_today"] = d.release_major_today.eq(1)
    masks["other_today"] = d.release_major_today.eq(0)
    for scale in ("z","rho"):
        err = d[["reference",*MODELS]]
        err = err.sub(d.actual_fisher_z,axis=0) if scale=="z" else np.tanh(err).sub(d.actual_correlation,axis=0)
        loss = err**2
        changed = d[MODELS].ne(d.reference,axis=0)
        for sample, mask in masks.items():
            if not mask.any():
                continue
            val = loss[mask].mean()
            bias = err[mask].mean()
            moves = changed[mask].groupby(d[DATE][mask]).any().sum()
            rows.append(pd.DataFrame(dict(target=d.target.iloc[0],base=label,sample=sample,
                     rows=mask.sum(),dates=d.loc[mask,DATE].nunique(),scale=scale,model=MODELS,
                     changed_dates=moves.to_numpy(),gain=100*(1-val[MODELS].to_numpy()/val.reference),
                     mse=val[MODELS].to_numpy(),reference_mse=val.reference,bias=bias[MODELS].to_numpy(),
                     reference_bias=bias.reference)))
    return pd.concat(rows,ignore_index=True)


def run():
    provenance = common.load_json(ROOT/"residuals/audit.json")
    scores, metrics, details, paths = [],[],[],[]
    groups = {"levels":[(k,"reference") for k in ABSOLUTE],
              "increments":[(k,"reference") for k in INCREMENT],
              "decomposition":[(k,"reference") for k in CHECK]+[("add_pre",k) for k in CHECK],
              "gates":[(k,"reference") for k in GATES]+[("pre_"+k,"reference") for k in GATES],
              "timed":[(k,"add_"+m) for k,(_,m) in GATES.items()]+[("pre_"+k,"add_pre") for k in GATES],
              "flags":[(k,"reference") for k in FLAGS],
              "paired":[("full","control"),("full","stale"),("full","reaction"),
                        ("releases","reaction"),("scaled_all","releases"),("add_full","add_stale")]}
    for h in (1,5):
        data = panel(h)
        data = data[data.fold.ge(9)].reset_index(drop=True)
        alarms = OUTPUT/f"alarms{h}.parquet"
        paths.append(alarms)
        risk = pd.read_parquet(alarms)
        np.testing.assert_array_equal(data[DATE],risk[DATE])
        for key in ("price","full"):
            prob = risk["tail_"+key]
            threshold = prob.shift().rolling(63).quantile(.90)
            if threshold[data.fold.gt(9)].isna().any():
                raise ValueError("Incomplete alert history")
            data["alert_"+key] = prob.gt(threshold)
        for suffix in ("etf","loo"):
            target = ("t1_" if h==1 else "t2_")+suffix
            path = OUT/f"residuals/{target}.parquet"
            if common.sha256_file(path)!=provenance[path.as_posix()]:
                raise ValueError("Source forecasts changed")
            paths.append(path)
            source = pd.read_parquet(path)
            for label, col in (("current","baseline" if target=="t1_etf" else "repeated_combined"),
                               ("earlier","baseline")):
                p = correct(source,data,h,col)
                p = p.join(data.set_index(DATE)[["spy_overnight","release_major_today"]],on=DATE,validate="m:1")
                sc, me = ev.evaluate(p,groups,sample=label)
                scores.append(sc)
                metrics.append(me)
                details.append(detail(p,h,label))
                if label=="current":
                    output = OUTPUT/f"stocks/{target}.parquet"
                    common.atomic_parquet(output,p)
                    paths.append(output)
                    print(target,len(p),int(p.extended.sum()),
                          sc.query("scale=='z' and model in ('add_full','add_reaction','add_news','on_joint') and reference=='reference'")[["model","gain"]].round(3).values.tolist(),flush=True)
    for name, rows in (("stock_scores",scores),("stock_metrics",metrics),("stock_sensitivity",details)):
        csv(RESULTS/f"{name}.csv",pd.concat(rows,ignore_index=True))
    common.atomic_json(RESULTS/"stock_inputs.json",{p.as_posix():common.sha256_file(p) for p in paths})


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
