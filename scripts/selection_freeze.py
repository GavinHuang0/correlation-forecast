"""4D. Reconcile results and pin the research forecasts without touching the registry."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import selection_benchmark as anchor
from scripts.selection_panel import (H,META,ROOT,OUT,STORE,DATE,MODELS,REFS,UPDATE,MACRO,TARGETS,
                                     incumbent,valid,common,csv)
from scripts.selection_scores import screen

RECIPES={"t1_etf":["combined","path_quarter","hy_refit252"],
         "t2_etf":["prior_only","path_quarter","hy_refit252","hy_refit63"],
         "t1_loo":["hy_path252"],"t2_loo":["hy_path252"]}
EVIDENCE=["panel.json","scoring.json","robustness/audit.json","hybrid/audit.json"]


def verify_sources():
    digests={}
    for name in EVIDENCE:
        path=ROOT/name
        digests[path.as_posix()]=common.sha256_file(path)
        for key,digest in json.loads(path.read_bytes())["files"].items():
            if digests.setdefault(key,digest)!=digest: raise ValueError("Conflicting inputs "+key)
    for name,digest in digests.items():
        if common.sha256_file(Path(name))!=digest: raise ValueError("Changed input "+name)
    fits=pd.read_csv(ROOT/"hybrid/fits.csv")
    memory=pd.read_csv(ROOT/"hybrid/memory.csv")
    weights=pd.read_csv(ROOT/"weights.csv")
    prior=weights[weights.available_dates.gt(0)]
    if (len(fits)!=80 or not (fits.last_label<fits.first_test).all()
            or len(memory)!=20 or not (memory.earlier_end<memory.first_test).all()
            or memory.min_lag.min()<1 or len(prior)!=24 or not (prior.last_label<prior.first_test).all()):
        raise ValueError("Unfinished outcomes used or missing training records")
    return digests


def audit_scores(p,s,rob,decisions):
    """Recompute loss ratios including all halves and check the independent 4C cohorts."""
    t=p.target.iat[0]
    valid(p,t)
    pred=p[list(MODELS+REFS)]
    near=lambda x,y: np.testing.assert_allclose(x,y,rtol=0,atol=1e-8)
    for scale,d in s.groupby("scale"):
        err=pred.sub(p.actual_fisher_z,axis=0) if scale=="z" else np.tanh(pred).sub(p.actual_correlation,axis=0)
        sq=err*err
        for key,v in [("gain",sq.mean()),*sq.groupby(p.fold).mean().iterrows()]:
            near(d[key],100*(1-d.model.map(v)/d.reference.map(v)))
        u=rob[rob.scale==scale].set_index("model")
        near(u.mse,sq[u.index].mean())
        z=decisions.set_index("model")
        near(z.gain if scale=="z" else z.raw,u.loc[z.index,"gain"])
        if scale=="z":
            for a,b in [("stocks","stock_wins"),("industries","sector_wins"),("wins","half_wins"),
                        ("total","vs_registered"),("offsets","offset_wins")]:
                near(z[a],u.loc[z.index,b])
    recheck=screen(p,s).set_index("model").sort_index()
    saved=decisions.set_index("model").sort_index()
    # The exported column also holds missing values on one-session targets.
    recheck["offsets"]=recheck.offsets.astype(float)
    pd.testing.assert_frame_equal(saved.fillna({"failed":""}),recheck,check_exact=False,atol=1e-8,rtol=0)
    chosen=saved[saved.selected]
    if (len(chosen)!=1 or chosen.index[0]!=anchor.CHOICES[t] or not chosen.passed.all()
            or chosen.index[0] in UPDATE+MACRO):
        raise ValueError("Unexpected choice "+t)


def snapshot(p):
    """Rebuild the exact chosen combinations from the component archives."""
    t=p.target.iat[0]
    def data(folder,columns):
        d=pd.read_parquet(STORE/f"{folder}/{t}.parquet",columns=META+columns)
        pd.testing.assert_frame_equal(p[META],d[META],check_exact=True)
        return d
    night=data("shocks/adjust",["combined","path_local"])
    old=data("shocks/checks",["prior_only","fixed25","overnight"])
    hybrid=data("selection/hybrid",["hy_refit252","hy_refit63","hy_path252"])
    previous=night.combined if H[t]==1 else old.prior_only
    np.testing.assert_array_equal(previous,p.current)
    if t.endswith("loo"):
        z=hybrid.hy_path252
    else:
        quarter=night.path_local+(old.fixed25-old.overnight)
        z=previous+quarter+hybrid.hy_refit252
        z=(z/3 if H[t]==1 else (z+hybrid.hy_refit63)/4).where(~p.extended,previous)
    chosen=p[anchor.CHOICES[t]]
    np.testing.assert_allclose(z,chosen,atol=1e-14,rtol=0)
    result=p[anchor.KEY+["end_date"]].assign(protected=p.extended,benchmark_z=chosen,
                    benchmark_rho=np.tanh(chosen),previous_2c_z=previous)
    anchor.check(result,t)
    return result


def publish(path,content):
    """Versioned data can be restored when absent. Never silently change a frozen file."""
    if path.exists():
        if path.read_bytes()!=content.encode("utf-8"):
            raise ValueError("Frozen file differs. Create a separate version for changes. "+str(path))
    else:
        common.atomic_text(path,content)


def main():
    digests=verify_sources()
    scores=pd.read_csv(ROOT/"scores.csv")
    decisions=pd.read_csv(ROOT/"screen.csv")
    rob=pd.read_csv(ROOT/"robustness/summary.csv")
    specs,tables,frames={},{},{}
    for t in TARGETS:
        p=pd.read_parquet(OUT/f"panel/{t}.parquet")
        audit_scores(p,scores[scores.target==t],rob[rob.target==t],decisions[decisions.target==t])
        d=snapshot(p)
        data=d.to_csv(index=False,date_format="%Y-%m-%d",lineterminator="\n",float_format="%.17g")
        path=anchor.DATA/f"{t}.csv"
        tables[path]=data
        frames[t]=d
        specs[t]=dict(model=anchor.CHOICES[t],equal_weight_components=RECIPES[t],
                      previous_2c=incumbent(t),sessions=H[t],rows=len(d),dates=d[DATE].nunique(),
                      protected=int(d.protected.sum()),file=path.as_posix(),
                      sha256=hashlib.sha256(data.encode()).hexdigest())
    manifest=dict(version=anchor.VERSION,scope="Retrospective news benchmark on 30 stocks. No registry change.",
                  as_of="09:00 America/New_York",last_outcome="2026-06-30",first_forecast="2024-07-01",
                  timing="Some legacy prices through 09:00. Overnight increments through 08:45. Live latency unverified.",
                  prediction_scale="Fisher z, arithmetic means before inverse transform",
                  news_features=False,targets=specs,key=anchor.KEY,
                  plan_digest=digests[(ROOT/"PLAN.md").as_posix()])
    manifest_text=json.dumps(manifest,sort_keys=True,indent=2)+"\n"
    if anchor.MANIFEST.exists() and anchor.MANIFEST.read_bytes()!=manifest_text.encode():
        raise ValueError("New manifest differs from v1")
    for path,data in tables.items(): publish(path,data)
    publish(anchor.MANIFEST,manifest_text)
    for t,p in frames.items():
        previous=anchor.load(t)
        pd.testing.assert_frame_equal(p,previous,check_exact=True,check_dtype=False)
        print(t,specs[t]["model"],len(p),p.protected.sum(),flush=True)
    picks=decisions.loc[decisions.selected].copy()
    csv(ROOT/"chosen.csv",picks)
    common.atomic_json(ROOT/"verification.json",dict(files=digests,matched_hashes=len(digests),
        paired_scores=len(scores),decisions=len(decisions),
        manifest_sha256=common.sha256_file(anchor.MANIFEST),
        forecast_rows=sum(len(p) for p in frames.values()),
        protected=sum(int(p.protected.sum()) for p in frames.values())))
    print("Verified",len(scores),"paired scores and",len(digests),"input and result files.")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
