"""Read version 1 of the news-study reference. Does not load labels or fit models."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

VERSION="v1"
MANIFEST=Path("experiments/forecast_transfer/selection/frozen")/VERSION/"manifest.json"
DATA=Path("outputs/forecast_transfer/selection/frozen")/VERSION
KEY=["target","fold","forecast_date","sector","stock"]
FIELDS=KEY+["end_date","protected","benchmark_z","benchmark_rho","previous_2c_z"]
CHOICES={"t1_etf":"mix_three","t1_loo":"hy_path252","t2_etf":"mix_four","t2_loo":"hy_path252"}


def check(pred,target):
    """One expected forecast per row, with no labels or outcome-derived flags."""
    if list(pred)!=FIELDS or pred.empty or pred.isna().any().any():
        raise ValueError("Unexpected benchmark schema")
    if (pred.duplicated(KEY).any() or not pred.target.eq(target).all()
            or not pred.protected.isin([True,False]).all()
            or (pred.end_date<pred.forecast_date).any()
            or not np.isfinite(pred[FIELDS[-3:]]).all().all()):
        raise ValueError("Bad benchmark value or key")
    if not (pred.loc[pred.protected,"benchmark_z"]==pred.loc[pred.protected,"previous_2c_z"]).all():
        raise ValueError("Unprotected earnings")
    np.testing.assert_allclose(np.tanh(pred.benchmark_z),pred.benchmark_rho,atol=1e-14,rtol=0)


def load(target):
    if target not in CHOICES: raise KeyError(target)
    manifest=json.loads(MANIFEST.read_bytes())
    config=manifest["targets"][target]
    path=DATA/(target+".csv")
    if (manifest["version"]!=VERSION or config["model"]!=CHOICES[target]
            or config["file"]!=path.as_posix()
            or hashlib.sha256(path.read_bytes()).hexdigest()!=config["sha256"]):
        raise ValueError("Frozen benchmark mismatch for "+target)
    p=pd.read_csv(path,parse_dates=["forecast_date","end_date"],float_precision="round_trip")
    check(p,target)
    if (len(p)!=config["rows"] or p.forecast_date.nunique()!=config["dates"]
            or int(p.protected.sum())!=config["protected"]):
        raise ValueError("Frozen sample changed")
    return p


def attach(panel,target):
    """Strict one-to-one join on all benchmark rows. Retain the supplied row order."""
    ref=load(target)
    if (set(ref).intersection(panel.columns)-set(KEY)-{"end_date"}) or len(panel)!=len(ref):
        raise ValueError("Overlapping fields or incomplete sample")
    keys=KEY+(["end_date"] if "end_date" in panel else [])
    result=panel.merge(ref,on=keys,how="left",validate="1:1",sort=False)
    if result.benchmark_z.isna().any(): raise ValueError("Mismatched forecast keys")
    if "extended" in result and not result.extended.eq(result.protected).all():
        raise ValueError("Earnings window differs")
    return result


if __name__=="__main__":
    for key in CHOICES:
        d=load(key)
        print(key,CHOICES[key],len(d),int(d.protected.sum()))
