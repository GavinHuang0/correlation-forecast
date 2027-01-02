"""Cross-check market forecast timing, exported values, event metrics and gains."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.forecast_transfer import OUT as STORE, ROOT as DOC, common

OUT=STORE/"macro/jump"
ROOT=DOC/"macro/jump"
DATE="forecast_date"


def main():
    checks={}
    for name in ("models","evidence"):
        for key,digest in json.loads((ROOT/f"{name}.json").read_bytes())["files"].items():
            if checks.setdefault(key,digest)!=digest:
                raise ValueError("Duplicate artifact changed")
    for key,expected in checks.items():
        if hashlib.sha256(Path(key).read_bytes()).hexdigest()!=expected:
            raise ValueError(key)
    logs=pd.read_csv(ROOT/"fits.csv")
    if len(logs)!=10 or not ((logs.last_label<logs.first_test)&(logs.last_prior_label<logs["first"])).all():
        raise ValueError("Model chronology")
    scores=pd.read_csv(ROOT/"scores.csv")
    metrics=pd.read_csv(ROOT/"metrics.csv")
    alerts=pd.read_csv(ROOT/"alerts.csv")
    summary={}
    count=0
    for h in (1,5):
        d=pd.read_parquet(OUT/f"h{h}.parquet")
        old=pd.read_parquet(STORE/f"shocks/detection/h{h}.parquet")
        previous=pd.read_parquet(STORE/f"adaptation/stress/market{h}.parquet").set_index(DATE).loc[d[DATE]]
        if not d[DATE].equals(old[DATE]) or d[DATE].duplicated().any():
            raise ValueError("Forecast alignment")
        np.testing.assert_allclose(d.actual,previous.market,rtol=0,atol=1e-10)
        np.testing.assert_allclose(d.prior5,previous.past,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(d.event,previous.jump)
        np.testing.assert_allclose(d.excess,np.maximum(0.,previous.change-.15),rtol=0,atol=1e-10)
        np.testing.assert_allclose(d.prob_night,old.p_night,rtol=0,atol=1e-10)
        np.testing.assert_allclose(d.prob_2b,old.p,rtol=0,atol=1e-10)
        full=pd.read_parquet(OUT/f"full{h}.parquet")
        pd.testing.assert_frame_equal(full.loc[full[DATE]>="2024-07-01"].reset_index(drop=True),d,check_exact=True)
        for alarm in alerts[alerts.horizon.eq(h)].itertuples():
            col=alarm.model
            if not d["prob_"+col].between(0,1).all():
                raise ValueError("Invalid probability")
            if col!="2b":
                np.testing.assert_allclose(d["tail_"+col],d["size_"+col]*d["prob_"+col],rtol=0,atol=1e-12)
            past=full["prob_"+col].shift(1).rolling(63).quantile(.9)
            flags=d["prob_"+col].to_numpy()>past.tail(len(d)).to_numpy()
            np.testing.assert_array_equal(flags,d["alert_"+col])
            if alarm.hits!=(d.event&flags).sum() or alarm.false_alarms!=(~d.event&flags).sum():
                raise ValueError("Alert counts")
        def residual(measure,model):
            target={"prob":"event","tail":"excess","size":"excess","level":"actual"}[measure]
            col=model if model.startswith(("direct_","constant_")) else measure+"_"+model
            return d[col]-d[target].astype(float)
        for row in scores[scores.horizon.eq(h)].itertuples():
            eligible=d.event if row.measure=="size" else d.event.notna()
            m=residual(row.measure,row.model).pow(2)
            r=residual(row.measure,row.reference).pow(2)
            masks={"gain":eligible,"jump":eligible&d.event,"ordinary":eligible&~d.event,
                   "report":eligible&d.release,"other":eligible&~d.release,"omit_25H1":eligible&d.fold.ne(11)}
            for k,mask in masks.items():
                if mask.any() and r[mask].sum()>0:
                    ref=100*(1-m[mask].sum()/r[mask].sum())
                    np.testing.assert_allclose(ref,getattr(row,k),rtol=0,atol=1e-8)
                    count+=1
        for row in metrics[(metrics.horizon==h)&(metrics.part=="all")].itertuples():
            err=residual(row.measure,row.model)
            if row.measure=="size":
                err=err[d.event]
            np.testing.assert_allclose([err.mean(),err.pow(2).mean()],[row.bias,row.mse],rtol=0,atol=1e-8)
        summary[str(h)]=dict(dates=len(d),alerts=int((alerts.horizon==h).sum()),
                             jumps=int(d.event.sum()),report_days=int(d.release.sum()))
    report=dict(coverage=summary,files=len(checks),paired_gains=count,logs=len(logs))
    common.atomic_json(ROOT/"verified.json",report)
    print(report)


if __name__=="__main__":
    main()
