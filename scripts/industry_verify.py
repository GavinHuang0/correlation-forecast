"""Reconcile saved evaluations to the scorecard and export a compact industry table."""
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.industry_forecasts import TARGETS, DATA, DEST, INDEX, LABELS, OUT, ROOT, common, csv


def verify():
    scores = pd.read_csv(DEST/"scores.csv")
    summary = pd.read_csv(DEST/"segments.csv")
    archive = pd.read_csv(ROOT/"scorecard/metrics.csv")
    check = {}
    for file,field in [("base/audit",None),("ridge/audit","files"),("replay","sha256"),
                       ("placebo/audit",None),("controls",None)]:
        obj = common.load_json(DEST/f"{file}.json")
        for name,expected in (obj[field] if field else obj).items():
            if name in check and check[name]!=expected:
                raise ValueError("Conflicting input snapshots")
            check[name] = expected
    for path,digest in check.items():
        if common.sha256_file(Path(path))!=digest:
            raise ValueError(f"Source has changed: {path}")
    table = []
    coverage = {}
    for t in TARGETS:
        panel = pd.read_parquet(DATA/f"{t}.parquet")
        earlier = pd.read_parquet(OUT/f"jumps/stocks/{t}.parquet")
        guarded = pd.read_parquet(OUT/f"protected/{t}.parquet",filters=[("fold",">=","fold_10")])
        placebo = pd.read_parquet(DATA/f"controls/{t}.parquet")
        for p in [earlier,guarded,placebo]:
            pd.testing.assert_frame_equal(p[[*INDEX,*LABELS,"extended"]],panel[[*INDEX,*LABELS,"extended"]])
        ref = earlier["reference" if t.startswith("t1") else "add_pre"]
        np.testing.assert_allclose(panel.pooled,ref,atol=1e-10,rtol=0)
        assert len(ref)==30*(501 if t.startswith("t1") else 485)
        names = ["partial","separate","half","separate_fixed","ridge_pooled","ridge_partial",
                 "ridge_separate","choose_global","choose_sector"]
        if t.startswith("t1"):
            names.extend(["partial_local","separate_local"])
        for sample in [panel[["pooled",*names]],placebo.filter(regex="^mix|^quarter")]:
            fixed = sample[panel.extended]
            if not fixed.eq(guarded.anchor_joint[panel.extended],axis=0).all().all():
                raise ValueError("Earnings protection changed")
        for scale in ("z","rho"):
            predicted = panel[["pooled",*names]]
            err = (predicted.sub(panel.actual_fisher_z,axis=0) if scale=="z" else
                   np.tanh(predicted).sub(panel.actual_correlation,axis=0))
            y = archive[(archive.target==t)&(archive.model=="candidate")&(archive.scale==scale)]
            np.testing.assert_allclose(np.sqrt(np.mean(err.pooled**2)),y.rmse.item(),atol=1e-10,rtol=0)
            for sector in ["all",*sorted(panel.sector.unique())]:
                block = err if sector=="all" else err[panel.sector==sector]
                mse = (block**2).mean()
                gain = 100*(1-mse/mse.pooled)
                selected = (scores if sector=="all" else summary[(summary.group=="sector")&(summary.value==sector)])
                matched = selected[(selected.target==t)&(selected.reference=="pooled")&
                                   (selected.scale==scale)&selected.model.isin(names)]
                np.testing.assert_allclose(gain[matched.model],matched.gain,atol=1e-9,rtol=0)
                table.append(dict(target=t,sector=sector,scale=scale,rows=len(block),
                        pooled_rmse=np.sqrt(mse.pooled),partial_rmse=np.sqrt(mse.partial),
                        separate_rmse=np.sqrt(mse.separate),
                        **{col+"_gain":gain[col] for col in names}))
        coverage[t] = dict(rows=len(panel),protected=int(panel.extended.sum()),dates=panel.forecast_date.nunique())
    csv(DEST/"by_industry.csv",table)
    audit = dict(checked_files=len(check),coverage=coverage,scorecard_matched=True,protection_exact=True)
    common.atomic_json(DEST/"verified.json",audit)
    print(audit)


if __name__=="__main__":
    verify()
