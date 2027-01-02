"""Exploratory checks on the PPI finding and on independently sourced weekly gaps."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import forecast_evidence as ev
from scripts.macro_stock import (ROOT,OUT,SOURCES,DATE,KEYS,META,TARGETS,PRICES,MARKET,
                                 BASE,ind,shifts,ridge,reference,csv,common)
from scripts.macro_features import standardize,assemble,KEYS as PRINTKEYS

SUP=ROOT/"supplement/ledger.csv"


def extra():
    """Use independently dated sources to augment only missing expectation rows."""
    d=pd.read_csv(ROOT/"inputs/prints.csv")
    q=pd.read_csv(SUP)
    if not q.publication_date.lt(q.release_date).all() or not q.forecast.notna().all():
        raise ValueError("Undated supplement")
    q=q[PRINTKEYS+["forecast"]].rename(columns={"forecast":"extra"})
    m=d.merge(q,on=PRINTKEYS,how="left",validate="1:1")
    if len(q)!=m.extra.notna().sum() or (m.weekly.notna()&m.extra.notna()).any():
        raise ValueError("Invalid supplementary source match")
    m["enhanced"]=m.weekly.fillna(m.extra)
    for _,g in m.groupby("indicator"):
        m.loc[g.index,"weekly_z"]=standardize(g.actual-g.enhanced)[0]
    return assemble(m,pd.read_csv(ROOT/"inputs/fed.csv"),"weekly")


def block(t,features):
    hist,original=reference(t)
    ref=pd.read_parquet(OUT/f"stock/{t}.parquet")
    pd.testing.assert_frame_equal(original,ref[original.columns])
    meta=original.copy()
    alternative=features["weekly"].set_index(DATE)
    ppi=alternative.ppi_known.eq(1)
    support=meta[DATE].map(ppi)
    meta["only_days"]=ref.ppi_only.where(support,meta.current)
    records=[]
    for tag,frame in features.items():
        if tag=="supplement":
            change,_=shifts(t,hist,frame,"supplement")
            for name in ["numerical","interact"]:
                meta["augmented_"+name]=meta.current+meta[DATE].map(change[name]).where(~meta.extended,0.)
            continue
        day=hist.groupby(["fold",DATE,"end_date"],as_index=False).resid.mean().merge(frame,on=DATE,validate="1:1")
        # Use identical available PPI dates for every consensus comparator.
        day=day[day[DATE].map(ppi)].copy()
        day["previous_z"]=day.ppi_z.shift(1).fillna(0.)
        day["previous_abs"]=day.ppi_abs.shift(1).fillna(0.)
        variants={"isolated":["ppi_z","ppi_abs"]}
        if tag=="weekly":
            variants.update(signed=["ppi_z"],magnitude=["ppi_abs"],stale=["previous_z","previous_abs"])
        for name,cols in variants.items():
            pred=pd.Series(0.,index=day.index)
            for f in ind.WINDOWS:
                tr,te=ind.jump.split(day,f)
                a,b=day[tr],day[te]
                pred.loc[te]=.5*(ridge(a,b,PRICES+cols,"resid")-ridge(a,b,PRICES,"resid"))
                records.append(dict(target=t,model=tag+"_"+name,fold=f,earlier=len(a),test=len(b),
                                  first_test=b[DATE].min(),last_label=a.end_date.max()))
            delta=meta[DATE].map(pred.set_axis(day[DATE])).fillna(0.).where(~meta.extended,0.)
            meta[tag+"_"+name]=meta.current+delta
    names=[k for k in meta.columns if k not in META and k!="current"]
    if not meta.loc[meta.extended,names].eq(meta.loc[meta.extended,"current"],axis=0).all().all():
        raise ValueError("Earnings changed")
    ppi_names=[n for n in names if not n.startswith("augmented")]
    if not meta.loc[~support,ppi_names].eq(meta.loc[~support,"current"],axis=0).all().all():
        raise ValueError("Shift outside eligible PPI days")
    rows={}
    rows["ppi"]=[(k,"current") for k in ppi_names]
    if "supplement" in features: rows["supplement"]=[(k,"current") for k in names if k.startswith("augmented")]
    scores,_=ev.evaluate(meta,rows,"all")
    def check(mask):
        data=meta[mask]
        mse=data[names+["current"]].sub(data.actual_fisher_z,axis=0).pow(2).mean()
        return 100*(1-scores.model.map(mse)/mse.current)
    mask=scores.scale.eq("z")
    scores["eligible_days"]=meta.loc[support,DATE].nunique()
    scores["ppi_dates_z"]=check(support).where(mask)
    scores["ex_25H1_z"]=check(meta.fold.ne("fold_11")).where(mask)
    scores["worst_omission_z"]=pd.concat([check(meta[DATE].ne(d)) for d in meta.loc[support,DATE].unique()],axis=1).min(axis=1).where(mask)
    return scores,meta,records


def main():
    files=[MARKET,OUT/"daily.parquet",OUT/"inputs/investing.parquet",OUT/"inputs/forex.parquet"]
    prices=pd.read_parquet(MARKET,columns=[DATE,"m_early","m_resp","m_resp_abs"])
    data={name:pd.read_parquet(f) for name,f in zip(["weekly","investing","forex"],files[1:])}
    if SUP.exists():
        data["supplement"]=extra()
        files.extend([SUP,ROOT/"inputs/prints.csv",ROOT/"inputs/fed.csv"])
    inputs={k:d.merge(prices,on=DATE,validate="1:1") for k,d in data.items()}
    tables,logs=[],[]
    for t in TARGETS:
        d,p,records=block(t,inputs)
        logs.extend(records)
        tables.append(d)
        path=OUT/f"followup/{t}.parquet"
        common.atomic_parquet(path,p)
        files.extend([path,OUT/f"stock/{t}.parquet"])
    for key,table in [("scores",pd.concat(tables,ignore_index=True)),("fits",logs)]:
        path=ROOT/f"followup/{key}.csv"
        csv(path,table)
        files.append(path)
    common.atomic_json(ROOT/"followup/audit.json",dict(files={p.as_posix():common.sha256_file(p) for p in files}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
