"""Exploratory replay of daily error updates before the complete earnings archive."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import forecast_evidence as ev
from scripts.adapt_fit import ind,ROOT,OUT,csv,common,DATE

MODELS=["full","smooth","match"]


def adjust(d,sessions,h):
    """Stock-level bias using completed prior OOS labels. Work within stocks to permit gaps."""
    d=d.sort_values(["stock",DATE]).reset_index(drop=True)
    updates=[]
    for _,g in d.groupby("stock"):
        starts=sessions.get_indexer(g[DATE])
        ends=starts+h-1
        if starts.min()<0 or not np.all(np.diff(starts)>0):
            raise ValueError("Invalid chronology")
        y=g.actual_fisher_z.to_numpy()[:,None]-g[MODELS].to_numpy()
        test=g.fold.ge("fold_03")
        q=g.loc[test].copy()
        ix=np.flatnonzero(test)
        anchors=q.groupby("fold")[DATE].transform("min")
        f=sessions.get_indexer(anchors)
        for name,query in (("online",starts[ix]),("frozen",f)):
            stop=np.searchsorted(ends,query,side="left")
            if stop.min()<126 or not (ends[stop-1]<query).all():
                raise ValueError("Insufficient completed labels")
            # Prefix sums of exponentially scaled observations avoid any forward input.
            w=np.exp2((ends-ends[0])/252.)
            total=np.cumsum(w[:,None]*y,axis=0)
            mass=np.cumsum(w)
            q[[m+"_"+name for m in MODELS]]=q[MODELS].to_numpy()+total[stop-1]/mass[stop-1,None]
        updates.append(q)
    return pd.concat(updates).sort_values([DATE,"sector","stock"]).reset_index(drop=True)


def main():
    sessions=ind.cal.cal.sessions()
    summary=[]
    files=[]
    groups={"daily_vs_fixed":[(k+"_online",k+"_frozen") for k in MODELS],
            "regime_same_updates":[(k+"_online","full_online") for k in MODELS[1:]],
            "combined":[(k+"_online","full_frozen") for k in MODELS[1:]]}
    for t in ind.TARGETS:
        path=OUT/f"base/{t}.parquet"
        raw=pd.read_parquet(path)
        h=ind.cal.HORIZONS[t]
        d=adjust(raw,sessions,h)
        # A change to the future cannot affect the earlier forecasts or their adjustments.
        check=raw.copy()
        cutoff=pd.Timestamp("2024-07-01")
        check.loc[check[DATE]>=cutoff,"actual_fisher_z"]+=5.
        prev=adjust(check,sessions,h)
        before=d[DATE]<cutoff
        pd.testing.assert_frame_equal(d[before],prev[before])
        for span,mask in [("early",before),("recent",~before),("combined",d[DATE].notna())]:
            summary.append(ev.evaluate(d[mask],groups,span)[0])
        dest=OUT/f"earlier/{t}.parquet"
        common.atomic_parquet(dest,d)
        files.extend([path,dest])
    s=pd.concat(summary,ignore_index=True)
    csv(ROOT/"earlier/scores.csv",s)
    common.atomic_json(ROOT/"earlier/audit.json",dict(files={k.as_posix():common.sha256_file(k) for k in files}))
    print(s.query("scale=='z' and family=='combined'")[["target","model","sample","gain","lo","hi","wins"]].round(3).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
