"""4B. Replay 1D risk-weighted forecasts with the overnight correction from 2A."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import adapt_replay as adapt, shock_adjust as shock
from scripts.shock_reference import STORE,HISTORY,TARGETS,H,DATE,META,KEYS,ind,csv,common

OUT=STORE/"selection/hybrid"
ROOT=HISTORY/"selection/hybrid"
BASES={"63":"match_online63","252":"match_online252","split":"joint_split",
       "smooth":"smooth_online252"}


def before_early(t,frame,sessions,flags,days):
    """Reconstruct 1D before its original market-level 08:30 control."""
    if H[t]==1:
        return ind.downstream(t,frame,sessions,flags,days)
    starts,ends=(sessions.get_indexer(frame[k].iloc[::30]) for k in (DATE,"end_date"))
    if (starts<0).any() or not (ends-starts==4).all():
        raise ValueError("Mismatched five-session labels")
    sector=pd.factorize(frame.sector.iloc[:30])[0]
    err=(frame.actual_fisher_z-frame.baseline).to_numpy().reshape(-1,30)
    eligible=(~frame.extended).to_numpy().reshape(-1,30)
    reversal=ind.updates.reversal(starts,ends,err,eligible,sector)[0][0].ravel()
    local=ind.residuals.add_compact(frame)[0].compact
    frame["combined"]=frame.baseline+.75*(local-frame.baseline+reversal)
    return ind.residuals.repeated(frame,"combined")[0]


def histories(t,days,previous):
    d,x=adapt.CAL.features(t)
    raw=adapt.CAL._align(d,pd.read_parquet(adapt.OUT/f"base/{t}.parquet"),list(adapt.MODELS))
    key="partial_local" if H[t]==1 else "partial"
    raw["tuned"]=ind.raw_fits(t,d,False)[key]
    levels,logs=adapt.memory(t,d,x,raw)
    p=ind.profile.baseline(t)
    pd.testing.assert_frame_equal(p[ind.INDEX],d.loc[d.fold.isin(adapt.CAL.TEST),ind.INDEX].reset_index(drop=True))
    fields=days.set_index(DATE)[["vix","vix_change","market_move","market_abs"]]
    work=p.join(fields.rename(columns={"vix_change":"vix_jump"}),on=DATE,validate="m:1")
    sessions=adapt.CAL.cal.sessions()
    flags=ind.gap_flags()
    data=p[ind.META].copy()
    use=data.fold.isin(ind.WINDOWS)
    pd.testing.assert_frame_equal(data.loc[use,ind.META].reset_index(drop=True),previous[ind.META],check_exact=True)
    for arm,name in BASES.items():
        frame=work.assign(baseline=levels[name].where(~p.extended,p.baseline))
        data[arm]=before_early(t,frame,sessions,flags,days)
        early=ind.early_adjustment(days,frame.assign(corrected=data[arm])) if H[t]==5 else 0.
        np.testing.assert_allclose((data[arm]+early)[use],previous[name],atol=1e-10,rtol=0)
    return data,logs


def split(d,f):
    """Cross-check chronological eligibility independently of the shared splitter."""
    tr,te=ind.jump.split(d,f)
    start=d.loc[te,DATE].min()
    if not ((d.end_date<start)==tr).all() or (d.loc[te,DATE]>d.loc[te,"end_date"]).any():
        raise ValueError("Training dates do not match available labels")
    return tr,te


def correction(t,d,market,name):
    """Repeat the market/sector/stock ridge fits on earlier eligible errors only."""
    eligible=~d.extended
    err=(d.actual_fisher_z-d[name]).where(eligible)
    by_date=err.groupby(d[DATE]).mean()
    residual=market[DATE].map(by_date)
    block=[DATE,"sector"]
    sector=err.groupby([d[DATE],d.sector]).transform("mean")
    sector_y=sector-d[DATE].map(by_date)
    stock_y=err-sector
    shifts=pd.DataFrame(np.nan,index=d.index,columns=["combined","path_local"])
    logs=[]
    for fold in ind.WINDOWS:
        i,j=split(d,fold)
        train,test=i&eligible,j&eligible
        a,b=split(market,fold)
        a &= residual.notna()
        if not np.array_equal(d.loc[train,DATE].unique(),market.loc[a,DATE]):
            raise ValueError("Mismatched market training dates")
        logs.append(dict(target=t,arm=name,fold=fold,train_rows=train.sum(),train_dates=a.sum(),
                         last_label=d.loc[train,"end_date"].max(),first_test=d.loc[j,DATE].min(),
                         test_rows=j.sum(),active=test.sum()))
        base=shock.PRICE+(shock.PRE if H[t]==5 else [])
        def broad(cols):
            return shock.fit(market,a,b,residual,cols)[0]
        def spread(delta):
            return d.loc[test,DATE].map(pd.Series(delta,index=market.loc[b,DATE]))
        prior=broad(base)
        sector_pred=shock.fit(d,train,test,sector_y,shock.SECTOR,[DATE])[0]
        stock_pred=shock.fit(d,train,test,stock_y,shock.STOCK,block)[0]
        local=sector_pred+stock_pred
        shifts.loc[test,"combined"]=.5*(spread(broad(base+shock.PATH+shock.BREADTH)-prior)+local)
        shifts.loc[test,"path_local"]=spread(broad(base+shock.PATH)-prior)+local
    shifts.loc[d.extended,:]=0.
    shifts=shifts.loc[d.fold.isin(ind.WINDOWS)].reset_index(drop=True)
    if not np.isfinite(shifts).all().all():
        raise ValueError("Incomplete overnight adjustment")
    return shifts,logs


def run(t,m,s):
    original=pd.read_parquet(shock.OUT/f"adjust/{t}.parquet")
    previous=pd.read_parquet(adapt.OUT/f"final/{t}.parquet")
    pd.testing.assert_frame_equal(original[META],previous[META],check_exact=True)
    np.testing.assert_allclose(previous.tuned,original.incumbent,atol=1e-10,rtol=0)
    days=ind.market_days(H[t])
    history,online=histories(t,days,previous)
    ref=pd.read_parquet(shock.OUT/f"reference/{t}.parquet")
    pd.testing.assert_frame_equal(ref[ind.META],history[ind.META],check_exact=True)
    history["control"]=ref.incumbent-ref.early
    d=history.merge(s[KEYS+shock.SECTOR+shock.STOCK],on=KEYS,how="left",validate="1:1")
    d[shock.SECTOR]=d.groupby([DATE,"sector"])[shock.SECTOR].transform("mean")
    market=days[[DATE,"fold","end_date",*shock.PRICE]].merge(m,on=DATE,validate="1:1")
    if d.x_obs.isna().any() or not np.array_equal(d[DATE].unique(),market[DATE]):
        raise ValueError("Missing overnight observations")
    control,logs=correction(t,d,market,"control")
    for k in control:
        np.testing.assert_allclose(original.incumbent+control[k],original[k],atol=1e-10,rtol=0)
    result=original[META].copy()
    for arm,name in BASES.items():
        change,records=correction(t,d,market,arm)
        logs.extend(records)
        result["hy_fixed"+arm]=previous[name]+(original.combined-original.incumbent)
        result["hy_refit"+arm]=previous[name]+change.combined
        if arm=="252":
            result["hy_path252"]=previous[name]+change.path_local
    preds=result.drop(columns=META)
    if not preds.loc[result.extended].eq(original.loc[result.extended,"incumbent"],axis=0).all().all():
        raise ValueError("Earnings forecasts changed")
    if not np.isfinite(preds).all().all() or result.end_date.max()>pd.Timestamp("2026-06-30"):
        raise ValueError("Invalid selection panel")
    return result,logs,online


def decomposition():
    """After selection candidates are fixed, separate the weight change from the breadth change."""
    rows=[]
    for t in TARGETS:
        p=pd.read_parquet(OUT/f"{t}.parquet")
        old=pd.read_parquet(adapt.OUT/f"final/{t}.parquet")
        pd.testing.assert_frame_equal(p[META],old[META],check_exact=True)
        base=old.match_online252
        for name,delta in [("full",2*(p.hy_refit252-base)),("path",p.hy_path252-base)]:
            for weight in (.5,1.):
                pred=base+weight*delta
                for subset,mask in [("all",p[DATE].notna()),("jump",p.jump),("other",~p.jump)]:
                    def mse(f):
                        return (p.actual_fisher_z[mask]-f[mask]).pow(2).mean()
                    rows.append(dict(target=t,subset=subset,features=name,weight=weight,
                                     rows=mask.sum(),dates=p.loc[mask,DATE].nunique(),
                                     mse=mse(pred),base_mse=mse(base),gain=100*(1-mse(pred)/mse(base))))
    csv(ROOT/"decomposition.csv",rows)


def main():
    m,s=shock.datasets()
    files=[shock.OUT/f"features/{k}.parquet" for k in ("market","stocks")]
    files.extend([STORE/"jumps/response.parquet",ind.DATA/"gap_flags.parquet"])
    logs,online=[],[]
    for t in TARGETS:
        panel,records,checks=run(t,m,s)
        path=OUT/f"{t}.parquet"
        common.atomic_parquet(path,panel)
        logs.extend(records)
        online.extend(checks)
        files.extend([path,STORE/f"jumps/market{H[t]}.parquet",STORE/f"protected/{t}.parquet"])
        files.extend(STORE/f"{k}/{t}.parquet" for k in ("industry/base","industry/ridge",
                     "adaptation/base","adaptation/final","shocks/reference","shocks/adjust"))
        print(t,panel.shape,flush=True)
    for name,table in [("fits",logs),("memory",online)]:
        path=ROOT/f"{name}.csv"
        csv(path,table)
        files.append(path)
    decomposition()
    files.append(ROOT/"decomposition.csv")
    common.atomic_json(ROOT/"audit.json",dict(bases=BASES,
                        files={p.as_posix():common.sha256_file(p) for p in files}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
