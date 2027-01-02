"""Verify 5G inputs, forecasts and paired losses, and record a reproducible checkpoint."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import news5g_eval as run, news5g_prepare as prep, news5g_episodes as episodes
from scripts.forecast_transfer import common, csv

R=run.ROOT
O=run.OUT


def check_audits():
    files={}
    for path in [R/"features.json",R/"eval_audit.json",R/"fiscal/audit.json",R/"filters/audit.json",
                 R.parent/"extractors/audit.json",R.parent/"reference/sample.json"]:
        manifest=json.loads(path.read_bytes())
        for name, sig in manifest["files"].items():
            if name not in files:
                files[name]=common.sha256_file(Path(name))
            if files[name]!=sig:
                raise ValueError("Hash mismatch in "+str(path)+" for "+name)
        files[path.as_posix()]=common.sha256_file(path)
    return files


def check_vectors():
    evidence=[]
    for tag in ("emb","qwen"):
        folder=O/"vectors"/tag
        info=json.loads((folder/"meta.json").read_bytes())
        if (info["runner"]!=common.sha256_file(Path("scripts/news5g_vectors.py"))
                or info["input_hash"]!=common.sha256_file(prep.PROMPTS)):
            raise ValueError("Changed 5G inference inputs")
        for task,n in [("article",17934),("firm",13053)]:
            blocks=[(k,v) for k,v in info["blocks"].items() if k.startswith(task+"_")]
            if sum(v["n"] for k,v in blocks)!=n:
                raise ValueError("Incomplete "+tag+" "+task)
            for k,v in blocks:
                if common.sha256_file(folder/(k+".npz"))!=v["sha256"]:
                    raise ValueError("Changed cached vectors")
            evidence.append(dict(tag=tag,task=task,revision=info["revision"],batch=info["batch"],
                                 n=n,seconds=sum(v["seconds"] for k,v in blocks),
                                 peak_mib=max(v["peak_mib"] for k,v in blocks),load=info["load_seconds"]))
    return evidence


def check_loss(target,pred,scores):
    # Reconstruct the paired MSE ratios directly from each local prediction column.
    p=run.panel(target)
    pd.testing.assert_frame_equal(p[run.frozen.KEY],pred[run.frozen.KEY])
    np.testing.assert_array_equal(pred.v1,p.benchmark_z)
    models=scores.query("sample=='all' and family=='v1'").model.unique().tolist()
    if "hybrid" not in models or not set(run.CONTROLS).issubset(models):
        raise ValueError("Missing 4B scores or controls")
    active=p.forecast_date.ge("2024-10-01" if target.startswith("t1") else "2024-11-01")
    shifts=pred[models].sub(pred.v1,axis=0)
    if shifts.abs().max().max()>.100000001 or shifts.loc[p.protected|~active].ne(0).any().any():
        raise ValueError("Earnings protection, warm-up or cap")
    for sample,mask in [("all",np.ones(len(p),bool)),("active",active),
                        ("after_march",p.forecast_date.ge("2026-04-01")),
                        ("refit_ex_spring",~run.spring(p))]:
        s=scores[scores["sample"].eq(sample)]
        if s.empty or not s.rows.eq(mask.sum()).all():
            raise ValueError("Sample size")
        for family,group in s.groupby("family"):
            kind=family if family in ("full","previous","path") else "refit_ex_spring" if sample=="refit_ex_spring" else ""
            def column(model):
                if not kind or model in ("v1","previous_2c","path_lag"):
                    return {"previous_2c":"previous_2c_z"}.get(model,model)
                return kind+"__"+model
            names=sorted(set(group.model)|set(group.reference))
            data=pred.loc[mask,[column(m) for m in names]].to_numpy()
            if not np.isfinite(data).all():
                raise ValueError("Nonfinite predictions")
            for scale, subset in group.groupby("scale"):
                y=p.loc[mask,"actual_fisher_z" if scale=="z" else "actual_correlation"].to_numpy()
                loss=((data if scale=="z" else np.tanh(data))-y[:,None])**2
                mse=pd.Series(loss.mean(axis=0),index=names)
                gains=100*(1-subset.model.map(mse)/subset.reference.map(mse))
                np.testing.assert_allclose(subset.gain,gains,rtol=0,atol=1e-8)
    return dict(target=target,rows=len(p),protected=int(p.protected.sum()),models=len(models),scores=len(scores))


def main():
    files=check_audits()
    csv(R/"runtime.csv",check_vectors())
    stats=pd.read_csv(R/"eval_scores.csv")
    forecasts=pd.read_parquet(O/"eval_predictions.parquet")
    checks=[]
    for target in run.frozen.CHOICES:
        predictions=forecasts.loc[forecasts.target.eq(target)].reset_index(drop=True)
        checks.append(check_loss(target,predictions,stats.loc[stats.target.eq(target)]))
    if sum(r["rows"] for r in checks)!=59160 or sum(r["protected"] for r in checks)!=8744:
        raise ValueError("Missing target")
    levels=pd.read_csv(R/"attribution.csv")
    full=levels.query("reference=='v1' and period=='all'").groupby(["target","scale","model"]).gain_pp.sum()
    scores=stats.query("sample=='all' and family=='v1'").set_index(["target","scale","model"])
    np.testing.assert_allclose(full,scores.loc[full.index,"gain"],rtol=0,atol=1e-8)
    control=pd.read_csv(R/"placebo_summary.csv").query("part=='all'")
    if not control.model.eq("hybrid").all() or len(control)!=16:
        raise ValueError("Incomplete supplemental controls")
    for row in control.itertuples():
        np.testing.assert_allclose(row.aligned,scores.loc[(row.target,row.scale,row.model),"gain"],atol=1e-8)
    jumps=pd.read_csv(R/"episode_summary.csv")
    detail=pd.read_csv(R/"eval_segments.csv").set_index(["target","scale","model","part"])
    for row in jumps.itertuples():
        if row.fit=="refit_ex_spring":continue
        part="jump" if row.fit=="all" else "jump_ex_spring"
        check=detail.loc[(row.target,row.scale,row.model,part)]
        np.testing.assert_allclose(row.gain,check.gain,rtol=0,atol=1e-8)
        if row.starts!=check.dates:raise ValueError("Episode count")
    more=[*Path("scripts").glob("news5g*.py"),*Path("tests").glob("test_news5g*.py"),
          *R.rglob("*.csv"),*R.rglob("*.md"),prep.PROMPTS,episodes.EPISODES,O/"vectors/qwen/meta.json",O/"vectors/emb/meta.json"]
    for path in more:
        files[path.as_posix()]=common.sha256_file(path)
    common.atomic_json(R/"verification.json",dict(verified=checks,files=files))
    print(checks)
    print("Verified",len(stats),"paired scores and recorded",len(files),"file hashes")


if __name__=="__main__":
    with threadpool_limits(limits=1):main()
