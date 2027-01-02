"""Audit scores and local snapshots independently of the extraction prompt or training fit."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from scripts.news5_score import ROOT,REPORT,OUT,EXTRACT,FIELDS,TASKS,G,E,MAP,prior,common,csv
from scripts.selection_benchmark import CHOICES,load


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2e-8)


def f1(y,z):
    return f1_score(y,z,average="macro",labels=np.unique(y),zero_division=0)


def audit_files():
    hashes={}
    for name in ["coverage/audit.json","events/audit.json","labels/audit.json","benchmark/audit.json",
                 "benchmark/stability.json"]:
        f=ROOT/name
        obj=json.loads(f.read_bytes())
        hashes[f.as_posix()]=prior.digest(f)
        for path,h in obj["files"].items():
            if hashes.setdefault(path,h)!=h: raise ValueError("Conflicting digest "+path)
    for name,h in hashes.items():
        if prior.digest(Path(name))!=h: raise ValueError("File changed "+name)
    return len(hashes)


def audit_scores():
    labels=prior.indexed(prior.read(prior.SILVER))
    meta=pd.read_csv(ROOT/"labels/splits.csv").set_index("article_id")
    general=pd.read_csv(REPORT/"general.csv")
    preds=pd.read_csv(REPORT/"predictions.csv")
    expected={}
    for field,vocab in FIELDS.items():
        expected[field]={k:list(vocab).index(v["labels"][field]) for k,v in labels.items()}
    count=0
    for (scheme,model),p in preds.groupby(["scheme","model"]):
        sub=general[(general["sample"]==scheme)&(general.model==model)].set_index("field")
        target=meta[meta[scheme]=="evaluation"].index
        if p.article_id.duplicated().any() or set(p.article_id)!=set(target):
            raise ValueError("Changed general split")
        scores=[]
        for field in FIELDS:
            truth=p.article_id.map(expected[field])
            v=f1(truth,p[field])
            close(v,sub.loc[field,"macro_f1"])
            close((truth==p[field]).mean(),sub.loc[field,"accuracy"])
            scores.append(v)
        close(np.mean(scores),sub.loc["mean","macro_f1"])
        count+=len(scores)+1
    group=pd.read_csv(REPORT/"bounded.csv").set_index(["sample","model"])
    probabilities=pd.read_csv(REPORT/"bounded_probabilities.csv",float_precision="round_trip")
    size=0
    for key,rows in probabilities.groupby(["sample","model"]):
        if rows.article_id.duplicated().any() or not meta.loc[rows.article_id,key[0]].eq("evaluation").all():
            raise ValueError("Unexpected bounded keys")
        actual=MAP[rows.article_id.map(expected[E]).to_numpy()]
        np.testing.assert_array_equal(actual,rows.actual)
        p=rows[list(TASKS[G])].to_numpy()
        # Direct option probabilities are stored at float32 precision.
        if not np.isfinite(p).all() or (p<0).any() or (p>1).any():
            raise ValueError("Out-of-range probability")
        np.testing.assert_allclose(p.sum(1),1,rtol=0,atol=np.finfo(np.float32).eps)
        close(f1(actual,p.argmax(1)),group.loc[key,"macro_f1"])
        close((p.argmax(1)==actual).mean(),group.loc[key,"accuracy"])
        close(np.square(p-np.eye(4)[actual]).sum(1).mean(),group.loc[key,"brier"])
        size+=1
    tests=probabilities.query("sample=='split' and model=='flan_w17'").article_id
    for tag in ("qwen","olmo","emb"):
        with np.load(OUT/f"probes/{tag}_research.npz",allow_pickle=False) as probe:
            tr=probe["trained_ids"].tolist()
            if len(set(tr))!=50 or set(tr).intersection(tests) or not meta.loc[tr,"split"].eq("development").all():
                raise ValueError("Label leakage")
    return count,size


def runtime():
    rows=[]
    for name in ("qwen","olmo","emb"):
        meta=json.loads((EXTRACT/name/"info.json").read_bytes())
        stats=dict(model=name,load_seconds=meta["load_seconds"],gpu=meta["gpu"],peak_mib=meta["peak_mib"],
                   revision=meta["revision"])
        if name=="emb":
            rows.append(dict(**stats,style="description",articles=300,seconds=meta["seconds"],
                             group_seconds=meta["seconds"],group_per_second=300/meta["seconds"]))
        else:
            styles={"compact","original"} if name=="olmo" else {"compact"}
            if set(meta["runs"])!=styles: raise ValueError("Missing prompt style")
            for k,run in meta["runs"].items():
                group=run["fields"]["group"]
                rows.append(dict(**stats,style=k,articles=300,seconds=run["seconds"],
                                 group_seconds=group,group_per_second=300/group))
    csv(REPORT/"runtime.csv",rows)


def main():
    hashes=audit_files()
    panel=sum(len(load(t)) for t in CHOICES)
    if panel!=59160: raise ValueError("Missing frozen rows")
    n,m=audit_scores()
    runtime()
    info=dict(checked_files=hashes,frozen_rows=panel,overall_and_field_scores=n,bounded_group_scores=m,
              runtime_hash=prior.digest(REPORT/"runtime.csv"))
    common.atomic_json(ROOT/"verification.json",info)
    print(info)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
