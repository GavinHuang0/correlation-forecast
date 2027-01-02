"""Recompute aggregate 1F gains from the held-out rows and check sample constraints."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.adapt_pilot import DATA, DEST, RULES, GROUPS, PRIMARY


def jump_summary(t,all_dates):
    ref = pd.read_parquet(PRIMARY/(t+".parquet"),columns=["forecast_date","jump","stock"])
    bydate = ref.groupby("forecast_date")
    assert bydate.stock.nunique().eq(30).all() and bydate.jump.nunique().eq(1).all()
    q = all_dates[all_dates.half>="2024H2"].copy()
    q["jump"] = q.forecast_date.map(bydate.jump.first())
    if q.jump.isna().any() or q[q.jump==1].forecast_date.nunique()!=(40 if t.startswith("t1") else 23):
        raise ValueError("Unexpected jump flags")
    subsets = {"jump": q[q.jump==1],"other": q[q.jump==0],"omit_2025H1":q[q.half!="2025H1"]}
    rows=[]
    for sample,x in subsets.items():
        for scale in ["z","rho"]:
            preds = x[list(RULES)]
            loss = (preds.sub(x.y,axis=0) if scale=="z" else np.tanh(preds).sub(x.rho,axis=0))**2
            mean = loss.mean()
            for k in RULES:
                rows.append(dict(target=t,sample=sample,scale=scale,rule=k,n=len(x),
                             dates=x.forecast_date.nunique(),mse=mean[k],gain=100*(1-mean[k]/mean.since2016)))
    return rows


def check():
    paths = json.loads((DEST/"hashes.json").read_text())
    for path,sha in paths.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=sha:
            raise ValueError(path)
    fits = pd.read_csv(DEST/"fits.csv")
    if not ((fits.train_last<fits.test_first).all() and len(fits)==4*13*4):
        raise ValueError("Timing or fold count")
    scores = pd.read_csv(DEST/"scores.csv")
    ref = scores.set_index(["target","period","sector","scale","rule"])
    rows,jumps = [],[]
    total = checked = 0
    for t in fits.target.unique():
        q = pd.read_parquet(DATA/(t+".parquet"))
        jumps.extend(jump_summary(t,q))
        if q.duplicated(["forecast_date","stock"]).any() or q.stock.nunique()!=12:
            raise ValueError("Unexpected evaluation composition")
        total += len(q[q.half>="2024H2"])
        for sector in ["both",*GROUPS]:
            s = q if sector=="both" else q[q.sector==sector]
            for scale in ["z","rho"]:
                forecast = s[list(RULES)].to_numpy()
                loss = ((forecast-s.y.to_numpy()[:,None])**2 if scale=="z" else
                        (np.tanh(forecast)-s.rho.to_numpy()[:,None])**2)
                # Verify both the signed effect and the direction counts at each frequency.
                mse = pd.DataFrame(loss,columns=list(RULES))
                half = s.half.to_numpy()
                for period,mask in [("primary",half>="2024H2"),("early",half<"2024H2"),
                                ("all",half>="2020H1"),*[(x,half==x) for x in sorted(set(half))]]:
                    test = mse.loc[mask]
                    avg = test.mean(axis=0)
                    gains = 100*(1-avg/avg.iloc[0])
                    wins = test.groupby(half[mask]).mean()
                    for rule in RULES:
                        rec = ref.loc[(t,period,sector,scale,rule)]
                        if int(rec.n)!=len(test) or abs(avg[rule]-rec.mse)>1e-9 or abs(gains[rule]-rec.gain)>1e-8:
                            raise ValueError("Disagreement with paired comparison")
                        checked+=1
                        if period in ("all","early","primary") and rule!="since2016":
                            rows.append(dict(target=t,sector=sector,period=period,scale=scale,
                                    rule=rule,wins=(wins[rule]<wins.since2016).sum(),halves=len(wins),
                                    gain=gains[rule],lo=rec.lo,hi=rec.hi))
    if total!=23664 or checked!=len(scores):
        raise ValueError((total,checked))
    out = pd.DataFrame(rows)
    pd.DataFrame(jumps).to_csv(DEST/"jumps.csv",index=False,float_format="%.10f")
    out.to_csv(DEST/"summary.csv",index=False,float_format="%.7f")
    report=dict(hashes=len(paths),fit_rows=len(fits),primary_forecasts=total,verified=checked)
    (DEST/"verification.json").write_text(json.dumps(report,indent=2))
    print(report)
    print(out.query("period!='early' and sector=='both' and scale=='z'").round(3).to_string(index=False))


if __name__=="__main__":
    check()
