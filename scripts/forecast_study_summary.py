"""Join all three experiments to verify matched rows and score earlier-only model choices."""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_regimes as reg, forecast_components as comp, forecast_evidence as ev
from scripts.forecast_transfer import INDEX, LABELS, ROOT, OUT, csv, common
from scripts.regime_adaptive import LIVE


def join(t):
    path = OUT/"regimes/adaptive"/f"{t}.parquet"
    p = pd.read_parquet(path)
    direct = ["anchor_joint"]
    families = {"direct": direct, "adaptive": LIVE,
                "regime": [m for m in reg.CASES if m not in ("delayed","wrong")],
                "component": [m+suffix+"_joint" for m in comp.METHODS for suffix in ("","10","25","50")]}
    sources = [path]
    for stage, name in [("regimes","regime"), ("components","component"), ("transfer","direct")]:
        if stage == "transfer":
            if t == "t2_loo":
                continue
            direct.extend([v for v in ev.menu_transfer() if v != "prior"])
        if name == "component":
            direct.extend(dict.fromkeys(comp.DIRECT[m]+"_joint" for m in comp.METHODS))
        path = OUT/stage/f"{t}_scored.parquet"
        sources.append(path)
        q = pd.read_parquet(path)
        if not p[INDEX].equals(q[INDEX]):
            raise ValueError("Different evaluation panels")
        checks = [*LABELS, "active", "prior"] + (["anchor_joint"] if stage != "transfer" else [])
        np.testing.assert_allclose(p[checks], q[checks],rtol=1e-10,atol=1e-10)
        cols = [k for k in families[name] if k not in p.columns]
        if name == "component":
            cols += [k for k in direct if k not in p.columns]
        p = pd.concat([p,q[cols]],axis=1)
    families["direct"] = list(dict.fromkeys(["prior",*direct]))
    return p,families,sources


def review(t):
    p, sets, sources = join(t)
    pairs = [("anchor_joint","active"),("both_recent","active"),("both_recent","anchor_joint"),
             ("recent126","anchor_joint"),("both_recent","recent126"),
             ("both_recent","recent252"),("recent252","anchor_joint"),("recent252","active"),
             ("tree25_joint","anchor_joint"),("logmatrix25_joint","anchor_joint"),
             ("continuous","anchor_joint"),("hard","anchor_joint")]
    if t != "t2_loo":
        pairs += [("anchor_joint","prior"),("both_"+ev.route(t)+"_post","prior")]
    groups = {"summary":pairs,
              "regime_search":[(m,"anchor_joint") for m in sets["regime"]+sets["adaptive"]]}
    scores, metrics = ev.evaluate(p,groups)
    selected, rows = None, []
    growing = []
    for stage in ("direct","component","regime","adaptive"):
        growing.extend(sets[stage])
        tmp, decisions = ev.select_prior(p,growing,label=stage)
        rows.extend(decisions)
        if selected is None:
            selected = tmp
        else:
            selected[stage] = tmp[stage]
    choose = [("direct","prior"), ("component","direct"), ("regime","component"),
              ("adaptive","regime"), ("adaptive","direct"), ("adaptive","anchor_joint")]
    later, later_met = ev.evaluate(selected,{"earlier_only":choose},"later")
    subsets = ev.breakdown(p,pairs,omit_halves=True)
    checks = []
    if t.startswith("t2"):
        positions = ev.cal.cal.sessions().get_indexer(p.forecast_date)
        for k in range(5):
            part = p[positions%5==k]
            for m,b in pairs:
                ratio = ((part[m]-part.actual_fisher_z)**2).sum()/((part[b]-part.actual_fisher_z)**2).sum()
                checks.append(dict(target=t, phase=k, rows=len(part), model=m, reference=b, gain=100*(1-ratio)))
    return (pd.concat([scores,later]),pd.concat([metrics,later_met]),pd.DataFrame(rows),
            subsets,pd.DataFrame(checks),sources)


def main():
    results = [review(t) for t in comp.TARGETS]
    for i,name in enumerate(["scores","metrics","selection","subsets","nonoverlapping"]):
        csv(ROOT/(name+".csv"),pd.concat([s[i] for s in results if not s[i].empty],ignore_index=True))
    common.atomic_json(ROOT/"prediction_hashes.json",{p.as_posix():common.sha256_file(p)
                                                       for result in results for p in result[-1]})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
