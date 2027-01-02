"""5F compare coverage on the jointly observed 5C, Fiscal.ai and SEC 8-K grid."""
from pathlib import Path
import pandas as pd

from scripts import selection_benchmark as frozen
from scripts.forecast_transfer import common,csv

ROOT=Path("experiments/forecast_transfer/news/providers")
LOCAL=Path("outputs/forecast_transfer/news/providers")
KEY=["forecast_date","stock"]
DAILY=ROOT/"alpaca/daily.csv"
FILINGS=LOCAL/"filings/flags.parquet"
BASE=LOCAL.parent/"routing/daily.parquet"
THIN={"EOG","UNP","WFC","GILD","QCOM"}


def combine(base,items,feed):
    d=base.merge(items,on=KEY,how="left",validate="1:1")
    d["name"]=d.visible.gt(0)
    d["nonresults"]=d.other & ~d.scheduled & ~d.results
    d["targeted"]=d.nonresults & d.specific
    d["overnight"]=d.targeted & d.overnight_specific
    if d.isna().any().any(): raise ValueError("Filing grid mismatch")
    matched=d.merge(feed,on=KEY+["sector"],validate="1:1")
    if len(matched)!=len(feed) or not matched.legacy.equals(matched.name):
        raise ValueError("Mismatched news controls")
    if not matched.added.equals(matched.alpaca_clean&~matched.name):
        raise ValueError("Mismatch with daily coverage")
    if not matched.cohort.eq("thin").equals(matched.stock.isin(THIN)):
        raise ValueError("Missing thin company")
    return d,matched


def summary(g,feed,flag):
    name=g.name
    added=~name&g[feed] if feed else pd.Series(False,index=g.index)
    sec=g[flag]&~name
    combined=name|added|sec
    if (name.sum()+added.sum()+(sec&~added).sum())!=combined.sum():
        raise ValueError("Double counted news and filings")
    return dict(rows=len(g),dates=g.forecast_date.nunique(),names=int(name.sum()),
                alpaca_added=int(added.sum()) if feed else None,filings_new=int(sec.sum()),
                both=int((sec&added).sum()) if feed else None,
                residual_filings=int((sec&~added).sum()),union=int(combined.sum()),
                baseline=name.mean(),share=combined.mean())


def main():
    v=pd.read_parquet(BASE,columns=KEY+["sector","visible"])
    f=pd.read_parquet(FILINGS)
    a=pd.read_csv(DAILY,parse_dates=["forecast_date"])
    full,matched=combine(v,f,a)
    if len(full)!=15030 or len(matched)!=1230 or matched.forecast_date.nunique()!=41:
        raise ValueError("Incomplete matched comparison")
    results=[]
    for horizon in ("t1","t2"):
        keys=frozen.load(horizon+"_etf")[KEY]
        peer=frozen.load(horizon+"_loo")[KEY]
        if not keys.sort_values(KEY).reset_index(drop=True).equals(peer.sort_values(KEY).reset_index(drop=True)):
            raise ValueError("Reference grids differ")
        for window,d,feeds in [("full",full,[None]),
                               ("matched",matched,["alpaca_clean","issuer_screen","strict","headline_only","without_shared_domains"])]:
            data=d.merge(keys,on=KEY,validate="1:1")
            for group,g in [("all",data),("thin",data[data.stock.isin(THIN)]),*data.groupby("sector"),*data.groupby("stock")]:
                for method in feeds:
                    for filings in ("nonresults","targeted","overnight"):
                        results.append(dict(horizon=horizon,window=window,group=group,method=method or "unavailable",
                                            filing=filings,**summary(g,method,filings)))
    report=pd.DataFrame(results)
    csv(ROOT/"joint.csv",report)
    paths=[DAILY,FILINGS,BASE,ROOT/"joint.csv",Path("scripts/news5f_joint.py"),
           frozen.MANIFEST,*(frozen.DATA/f"{k}.csv" for k in frozen.CHOICES)]
    common.atomic_json(ROOT/"joint.json",dict(files={p.as_posix():common.sha256_file(p) for p in paths}))
    print(report.query("group in ['all','thin'] and method in ['unavailable','alpaca_clean']").round(4).to_string(index=False))


if __name__=="__main__":
    main()
