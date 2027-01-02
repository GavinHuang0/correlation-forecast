"""Compare the research short list with both original benchmarks on identical rows."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_evidence as ev
from scripts.forecast_transfer import ROOT, OUT, INDEX, LABELS, common, csv
from scripts.jump_stocks import MODELS
from scripts.residual_profile import BASES

DEST = ROOT/"scorecard"
REGISTRY = Path("models/active/registry.json")
STAGES = ["persistence","registered","direct","calibrated","residual","pre_open","overnight","candidate"]


def matched(route):
    t = route["target"]
    n = 501 if t.startswith("t1") else 485
    def read(path, model=None):
        filters = [("fold",">=","fold_10"),("fold","<=","fold_13")]
        if model:
            filters.extend([("model","=",model),("target","=",t)])
        d = pd.read_parquet(path,filters=filters)
        if len(d)!=30*n or d.duplicated(INDEX).any() or not d.target.eq(t).all():
            raise ValueError(f"Invalid {t} panel for {path}")
        return d.set_index(INDEX).sort_index()

    original = read(route["prediction_artifact"],route["model"])
    naive = read("outputs/quant_training/v2/rung_01/predictions.parquet","persistence")
    direct,guard,errors,jumps = [read(OUT/stage/f"{t}.parquet") for stage in
                                ["regimes/adaptive","protected","residuals","jumps/stocks"]]
    for q in (naive,direct,guard,errors,jumps):
        pd.testing.assert_index_equal(q.index,original.index)
        np.testing.assert_allclose(q[LABELS],original[LABELS],atol=1e-12,rtol=0)
    for a,b in [(original.predicted_fisher_z,direct.active),
                (original.persistence_fisher_z,naive.predicted_fisher_z),
                (guard.anchor_joint,direct.anchor_joint),(guard[BASES[t]],errors.baseline),
                (errors.baseline if t=="t1_etf" else errors.repeated_combined,jumps.reference)]:
        np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)
    df = original[["target",*LABELS]].copy()
    df["persistence"],df["registered"] = naive.predicted_fisher_z,original.predicted_fisher_z
    df["direct"],df["calibrated"] = direct.anchor_joint,errors.baseline
    df["residual"],df["pre_open"],df["overnight"] = jumps.reference,jumps.add_pre,jumps.only_overnight
    df["candidate"] = df.residual if t.startswith("t1") else df.pre_open
    np.testing.assert_array_equal(df.candidate[guard.extended],df.direct[guard.extended])
    # Score the final two archived variant families separately. No selection feeds the short list.
    rows = []
    base = (df.registered-df.actual_fisher_z).pow(2).mean()
    for stage, choices in (("residuals",errors.loc[:,"baseline":].drop(columns="baseline")),
                           ("jumps",jumps[MODELS])):
        loss = choices.sub(df.actual_fisher_z,axis=0).pow(2).mean()
        if not np.isfinite(loss).all():
            raise ValueError("Incomplete candidate")
        rows.extend(dict(target=t,study=stage,model=col,z_rmse=np.sqrt(value),
                         gain_vs_registered=100*(1-value/base)) for col,value in loss.items())
    return df.reset_index(),rows


def main():
    registry = common.load_json(REGISTRY)
    sc,metrics,sectors,variants = [],[],[],[]
    comparisons = {"matched":[("candidate","registered"),("candidate","persistence"),
                              ("registered","persistence")],
                   "stages":[(m,"registered") for m in STAGES[2:-1]]}
    for route in registry["quantitative_models"]:
        df,rows = matched(route)
        variants.extend(rows)
        scores,me = ev.evaluate(df,comparisons)
        sc.append(scores)
        metrics.append(me)
        for sec,block in df.groupby("sector"):
            loss = block[STAGES].sub(block.actual_fisher_z,axis=0).pow(2).mean()
            sectors.append(dict(target=route["target"],sector=sec,rows=len(block),
                     gain_vs_registered=100*(1-loss.candidate/loss.registered),
                     gain_vs_persistence=100*(1-loss.candidate/loss.persistence),
                     incremental_pre_open=100*(1-loss.pre_open/loss.residual)))
    scores = pd.concat(sc,ignore_index=True)
    csv(DEST/"scores.csv",scores)
    csv(DEST/"metrics.csv",pd.concat(metrics,ignore_index=True))
    csv(DEST/"industries.csv",sectors)
    ranking = pd.DataFrame(variants).sort_values(["target","z_rmse"])
    csv(DEST/"variants.csv",ranking)
    print(scores.query("scale=='z' and family=='matched'")[["target","model","reference","gain","lo","hi","wins"]].round(3).to_string(index=False))
    print(ranking.groupby("target").head(1).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
