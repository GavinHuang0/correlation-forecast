"""Post-selection 4B checks against the locked forecasts. Nothing here selects v1."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import selection_benchmark as anchor, forecast_evidence as ev
from scripts.selection_panel import ROOT,OUT,STORE,DATE,META,TARGETS,WINDOWS,common,csv
from scripts.macro_stock import reference,BASE,ridge,MARKET


def refit(hist,daily):
    data=hist.groupby(["fold",DATE,"end_date"],as_index=False).resid.mean()
    day=data.merge(daily,on=DATE,how="left",validate="1:1")
    if day.report.isna().any(): raise ValueError("Missing calendar")
    day=day[day.report.eq(1)].copy()
    logs=[]
    day["prices"]=day["ppi"]=0.
    for f in WINDOWS:
        valid=day.fold.eq(f)
        start=data.loc[data.fold==f,DATE].min()
        tr=day.loc[day.end_date.lt(start)&day.resid.notna()]
        if tr.empty or tr.end_date.max()>=start: raise ValueError("Invalid date split")
        te=day[valid]
        # The same inputs are available on every report date irrespective of survey existence.
        base=ridge(tr,te,BASE,"resid")
        add=ridge(tr,te,BASE+["ppi_z","ppi_abs"],"resid")
        day.loc[valid,"prices"]=.5*base
        day.loc[valid,"ppi"]=.5*(add-base)*te.ppi_known
        logs.append(dict(fold=f,first_test=start,last_label=tr.end_date.max(),dates=len(tr),
                         reports=len(te),ppi=int(te.ppi_known.sum())))
    return day.set_index(DATE)[["prices","ppi"]],pd.DataFrame(logs)


def main():
    calendar=STORE/"macro/enhanced/daily.parquet"
    d=pd.read_parquet(calendar)
    prices=pd.read_parquet(MARKET,columns=[DATE,"m_early","m_resp","m_resp_abs"])
    daily=d.merge(prices,on=DATE,validate="1:1")
    files=[calendar,MARKET,anchor.MANIFEST]
    scores,logs=[],[]
    for t in TARGETS:
        path=OUT/f"panel/{t}.parquet"
        p=pd.read_parquet(path,columns=META+["current","ppi","report_prices","report_both"])
        a=anchor.attach(p,t)
        np.testing.assert_array_equal(a.current,a.previous_2c_z)
        hist,base=reference(t)
        pd.testing.assert_frame_equal(p[META],base[META],check_exact=True)
        use=hist[DATE].ge(a[DATE].min())
        hist.loc[use,"resid"]=(a.actual_fisher_z-a.benchmark_z).where(~a.extended).to_numpy()
        shift,log=refit(hist,daily)
        logs.append(log.assign(target=t))
        frame=a[META].assign(frozen=a.benchmark_z)
        for name,key in [("ppi","ppi"),("prices","report_prices"),("both","report_both")]:
            frame["transfer_"+name]=a.benchmark_z+(a[key]-a.current)
        for key in ["prices","ppi"]:
            diff=a[DATE].map(shift[key]).fillna(0.).where(~a.extended,0.)
            frame["refit_"+key]=frame.frozen+diff
        frame["refit_both"]=frame.refit_prices+(frame.refit_ppi-frame.frozen)
        cases=[(k,"frozen") for k in frame if k not in META+["frozen"]]
        if not frame.loc[a.extended,[k for k,_ in cases]].eq(frame.loc[a.extended,"frozen"],axis=0).all().all():
            raise ValueError("Changed protection")
        if log.reports.sum()!=85 or log.ppi.sum()!=23: raise ValueError("Wrong eligibility")
        s,_=ev.evaluate(frame,{"post_selection":cases},"all")
        scores.append(s)
        archive=OUT/f"report_tests/{t}.parquet"
        common.atomic_parquet(archive,frame)
        files.extend([path,archive,anchor.DATA/f"{t}.csv",STORE/f"shocks/reference/{t}.parquet",
                      STORE/f"shocks/checks/{t}.parquet"])
    for key,blocks in [("fits",logs),("scores",scores)]:
        table=ROOT/f"report_tests/{key}.csv"
        csv(table,pd.concat(blocks,ignore_index=True))
        files.append(table)
    common.atomic_json(ROOT/"report_tests/audit.json",dict(files={p.as_posix():common.sha256_file(p) for p in files}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
