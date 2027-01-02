"""5H.5. Use only pre-existing prior-market alerts to time the industry correction."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import news5i_eval as run, shock_detect
from scripts.news5i_eval import ROOT, OUT, e, stress, common, csv

ALERTS = OUT.parents[1] / "shocks/detection"
DETECT = ROOT.parents[1] / "shocks/detection/models.json"
INDUSTRIES = [f"m{d}_{tag}_industry" for d in (0,60,120) for tag in ("direct","hybrid")]
FILINGS = [f"m{d}_filing_overnight" for d in (30,60)]


def alerts(dates, horizon):
    expected = json.loads(DETECT.read_bytes())["files"]
    selected, full = [ALERTS / f"{name}{horizon}.parquet" for name in ("h","full")]
    for path in (selected, full):
        if common.sha256_file(path) != expected[path.as_posix()]:
            raise ValueError("Changed detection series")
    s = pd.read_parquet(selected,columns=["forecast_date","alert_lag"]).set_index("forecast_date")
    history = pd.read_parquet(full,columns=["forecast_date","p_lag"]).set_index("forecast_date")
    if not history.index.is_monotonic_increasing or not history.index.is_unique:
        raise ValueError("Wrong alert history")
    _, signals = shock_detect.trailing(history.p_lag)
    np.testing.assert_array_equal(s.alert_lag, pd.Series(signals,index=history.index).loc[s.index])
    np.testing.assert_array_equal(dates.unique(),s.index)
    return dates.map(s.alert_lag).to_numpy(bool)


def apply_rule(base, signal, on):
    if on.dtype != bool or on.shape != base.shape or signal.shape != base.shape:
        raise ValueError("Misaligned rule")
    return np.where(on, signal, base)


def generate(p, pred, x, pos, keep, sets, on, omit):
    z = p.benchmark_z.to_numpy()
    y = p.actual_fisher_z.to_numpy() - z
    names = {}
    pairs = {"v1": [], "timing": [], "alignment": [], "always": []}
    train, _ = e.monthly_plan(p,keep,omit=omit)
    prefix = stress.REFIT if omit else ""
    include = ~e.g.spring(p).to_numpy() if omit else np.ones(len(p),bool)
    eligible = include & on
    order = np.arange(len(x)).reshape(-1,5,6)
    for source in INDUSTRIES + FILINGS:
        now, lag, joint = [pred[prefix + source + k].to_numpy() for k in ("","_lag","_joint")]
        if source in INDUSTRIES:
            candidates = {"now":apply_rule(z,now,on), "lag":apply_rule(z,lag,on),
                          "joint":apply_rule(z,joint,on), "extra":apply_rule(lag,joint,on),
                          "always":now,"prior":lag,"both":joint}
            for a,b in [("now","lag"),("joint","lag"),("extra","prior")]:
                pairs["timing"].append((source+"_"+a,source+"_"+b))
            for a,b in [("now","always"),("joint","both"),("lag","prior")]:
                pairs["always"].append((source+"_"+a,source+"_"+b))
            mat = x[sets[source]].to_numpy()
            axis,kind = 1,"now"
        else:
            candidates = {"prior":lag}
            mat = x[sets[source+"_lag"]].to_numpy()
            axis,kind = 2,"prior"
        for k in range(order.shape[axis]):
            values = mat[np.roll(order,k,axis=axis).ravel()[pos]]
            fit = z + e.correction(values,y,train)
            if k == 0:
                np.testing.assert_allclose(fit[include],(now if axis==1 else lag)[include],atol=1.e-12,rtol=0)
                continue
            name = "rot"+str(k)
            candidates[name] = apply_rule(z,fit,eligible) if axis == 1 else fit
            pairs["alignment"].append((source+"_"+kind,source+"_"+name))
        names.update({source+"_"+key:values for key, values in candidates.items()})
    pairs["v1"] = [(key,"v1") for key in names]
    table = pd.DataFrame(dict(v1=z,**names))
    if not np.isfinite(table.loc[include]).all().all():
        raise ValueError("Missing rule predictions")
    delta = table.loc[include].sub(z[include],axis=0)
    if delta.loc[p.protected[include]].ne(0).any().any() or delta.abs().max().max()>.100000001:
        raise ValueError("Earnings or cap changed")
    return table, pairs, include


def main():
    inputs = json.loads((ROOT/"evaluation.json").read_bytes())["files"]
    for path, value in inputs.items():
        if common.sha256_file(Path(path)) != value:
            raise ValueError("Changed input "+path)
    raw = pd.read_parquet(OUT/"predictions.parquet")
    x = pd.read_parquet(OUT/"timing.parquet")
    sets = json.loads((OUT/"designs.json").read_bytes())
    episodes = pd.read_csv(stress.EPISODES,parse_dates=["first","last_start","last_end"])
    episodes = episodes.query("model == 'registered' and scale == 'z'")
    tables = {"regime_scores":[], "regime_segments":[], "regime_jumps":[], "alerts":[]}
    results = []
    for target in e.g.frozen.CHOICES:
        p,pos,keep = e.target_grid(x,target)
        pred = raw.loc[raw.target.eq(target)].reset_index(drop=True)
        pd.testing.assert_frame_equal(p[e.g.frozen.KEY],pred[e.g.frozen.KEY])
        on = alerts(p.forecast_date,1 if target.startswith("t1") else 5)
        cases = episodes[episodes.target.eq(target)]
        ids = stress.membership(p,cases)
        _, fits = e.monthly_plan(p,keep)
        active = p.forecast_date.ge(fits.loc[fits.ready,"first_test"].min()) & on
        n = p.loc[active,"forecast_date"].nunique()
        hits = p.loc[active & p.jump,"forecast_date"].nunique()
        tables["alerts"].append(dict(target=target,active_alerts=n,jump_starts=hits,
            other_alerts=n-hits,episodes=ids[active & p.jump].nunique(),eligible=int((active & ~p.protected).sum())))
        frames = [pred[[*e.g.frozen.KEY,"end_date","protected"]].assign(alert=on)]
        for omit in [False,True]:
            values, pairs, include = generate(p,pred,x,pos,keep,sets,on,omit)
            sample = "refit_ex_spring" if omit else "all"
            scores,_ = e.g.compare(p[include],values[include],pairs,sample)
            tables["regime_scores"].append(scores)
            if omit:
                frames.append(values.drop(columns="v1").where(include[:,None].repeat(len(values.columns)-1,axis=1))
                              .add_prefix(stress.REFIT))
            else:
                frames.append(values)
                masks = {"all":p.jump.notna(),"jump":p.jump,"ordinary":~p.jump & ~p.protected,
                         "alert":active,"false_alarm":active & ~p.jump,"alert_jump":active & p.jump}
                tables["regime_segments"].append(e.g.segments(p,values,masks))
        saved = pd.concat(frames,axis=1)
        names = [m for m in values if m != "v1"]
        stress.validate(p,saved,names)
        _, stats = stress.episode_scores(p,saved,cases,names)
        tables["regime_jumps"].append(stats)
        results.append(saved)
        print(tables["alerts"][-1],flush=True)
    common.atomic_parquet(OUT/"regimes.parquet",pd.concat(results,ignore_index=True))
    for name,rows in tables.items():
        csv(ROOT/(name+".csv"),rows if name=="alerts" else pd.concat(rows,ignore_index=True))
    paths = [ROOT/"evaluation.json",ROOT/"REGIME_PLAN.md",DETECT,OUT/"regimes.parquet",
             Path("scripts/news5i_regimes.py"),Path("scripts/shock_detect.py")]
    paths += [ALERTS/f"{k}{h}.parquet" for k in ("h","full") for h in (1,5)]
    paths += [ROOT/(name+".csv") for name in tables]
    common.atomic_json(ROOT/"regime.json",dict(files={p.as_posix():common.sha256_file(p) for p in paths}))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
