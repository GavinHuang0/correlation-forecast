"""3A/3B. Match vintage observations to advance surveys, then scale with past errors only."""
import numpy as np
import pandas as pd
from scripts.shock_reference import STORE,HISTORY,common,csv,DATE

ROOT=HISTORY/"macro"
OUT=STORE/"macro"
RELEASE="release_date"
KEYS=[RELEASE,"indicator","period"]
KINDS=("cpi","ppi","jobs","fed")
SOURCES=("weekly","investing","forex","strict","survey_fed","no_fed","statement","lag_one")
BLSDATES=ROOT/"bls/releases.csv"
OFFICIAL=ROOT/"bls/prints.csv"
SURVEY=ROOT/"weekly/survey.csv"
CALENDAR=ROOT/"calendar/verification.csv"
FED=ROOT/"fed/ledger.csv"
ORIG=STORE/"jumps/calendar.parquet"
MARKET=STORE/"shocks/features/market.parquet"


def standardize(error,minimum=6):
    """Surprises are measured from zero, scaled by prior 24 available RMSEs."""
    z=error.dropna()
    scale=z.pow(2).shift(1).rolling(24,min_periods=minimum).mean().pow(.5).reindex(error.index)
    scaled=(error/scale.where(scale.gt(0))).clip(-3,3)
    return scaled,scale


def build_ledger():
    data=pd.read_csv(CALENDAR)
    np.testing.assert_allclose(data.actual_official,data.actual,atol=1e-9)
    np.testing.assert_allclose(data.actual_official,data.ff_actual,atol=1e-9)
    obs=pd.read_csv(OFFICIAL)
    df=obs.merge(data[data.indicator.ne("fed")][KEYS+["forecast","ff_forecast","actual_official"]],
                 on=KEYS,how="left",validate="1:1").merge(pd.read_csv(SURVEY),on=KEYS,how="left",validate="1:1")
    if len(df)!=316 or not df.actual.eq(df.actual_official).all(): raise ValueError("Unverified print")
    available=df.weekly.notna()
    if not (df.loc[available,"published"]<df.loc[available,RELEASE]).all():
        raise ValueError("Late weekly report")
    df["kind"]=df.indicator.map(dict(cpi="cpi",core_cpi="cpi",ppi="ppi",core_ppi="ppi",
                                       nfp="jobs",unemployment="jobs"))
    df=df.sort_values([RELEASE,"indicator"]).reset_index(drop=True)
    for model,name in [("weekly","weekly"),("investing","forecast"),("forex","ff_forecast")]:
        df[model+"_err"]=df.actual-df[name]
        for _,g in df.groupby("indicator"):
            z,rms=standardize(g[model+"_err"])
            df.loc[g.index,model+"_rms"]=rms
            df.loc[g.index,model+"_z"]=z
    if df.kind.isna().any(): raise ValueError("Unsupported indicator")
    csv(ROOT/"inputs/prints.csv",df)
    fed=pd.read_csv(FED).merge(data.loc[data.indicator.eq("fed"),[RELEASE,"actual_official","forecast"]],
                               on=RELEASE,how="left",validate="1:1")
    for name in ["path","statement","mp1"]:
        fed[name+"_z"],fed[name+"_scale"]=standardize(fed[name+"_bp"])
    # One unit is the typical 25 bp policy increment. Most historical misses equal zero.
    fed["survey_z"]=((fed.actual_official-fed.forecast)*4).clip(-3,3)
    csv(ROOT/"inputs/fed.csv",fed)
    return df,fed


def assemble(df,fed,source,record=False):
    if source not in SOURCES: raise ValueError(source)
    base=source if source in ("investing","forex") else "weekly"
    q=df[[RELEASE,"kind","indicator",base+"_z"]].rename(columns={base+"_z":"z"}).copy()
    q.loc[q.indicator.eq("unemployment"),"z"]*=-1.
    by=q.groupby([RELEASE,"kind"]).z
    info=by.mean().rename("z").to_frame().join(by.count().rename("n")).join(
        q.assign(size_z=q.z.abs()).groupby([RELEASE,"kind"]).size_z.mean().rename("abs"))
    events=pd.read_csv(BLSDATES)[[RELEASE,"kind"]].replace({"empsit":"jobs"})
    events=events.merge(info.reset_index(),on=[RELEASE,"kind"],how="left",validate="1:1")
    if source=="strict":
        events.loc[events.n.ne(2),["z","abs"]]=np.nan
    col={"survey_fed":"survey_z","statement":"statement_z"}.get(source,"path_z")
    policy=fed[[RELEASE,DATE,col]].rename(columns={col:"z"}).assign(kind="fed")
    policy["abs"]=policy.z.abs()
    if source=="no_fed":
        policy[["z","abs"]]=np.nan
    events=pd.concat([events,policy],ignore_index=True)
    days=pd.read_parquet(ORIG)
    m=pd.read_parquet(MARKET)
    pd.testing.assert_series_equal(days[DATE],m[DATE])
    dates=pd.DatetimeIndex(days[DATE])
    events=events[events[RELEASE].between("2022-11-01","2026-06-30")].copy()
    date=pd.to_datetime(events[RELEASE])
    ix=dates.searchsorted(date)
    ix=np.where(events.kind.eq("fed"),dates.searchsorted(date,side="right"),ix)
    original=events.loc[events.kind.eq("fed"),DATE]
    events[DATE]=dates[ix]
    if not np.array_equal(pd.to_datetime(original),events.loc[original.index,DATE]):
        raise ValueError("Fed timing mismatch")
    if source=="lag_one":
        events[DATE]=dates[ix+1]
    events["same_day"]=events[DATE]==date
    events["known"]=events.z.notna().astype(int)
    events["day"]=1
    if events.duplicated([DATE,"kind"]).any(): raise ValueError("Multiple same-family releases")
    if source=="weekly" and record:
        csv(ROOT/"inputs/events.csv",events.sort_values(DATE))
    frame=days[[DATE]].copy()
    for k in KINDS:
        block=events[events.kind.eq(k)].set_index(DATE)
        for key in ("day","known","z","abs"):
            frame[k+"_"+key]=frame[DATE].map(block[key]).fillna(0.).astype(float)
        if source!="lag_one":
            field="cal_"+(k if k!="fed" else "fed_prev")
            np.testing.assert_array_equal(frame[k+"_day"],days[field])
    current=frame[DATE].isin(events.loc[events.same_day,DATE])
    if source=="weekly":
        np.testing.assert_array_equal(current,days.release_major_today.astype(bool))
    signed=frame[["cpi_z","ppi_z","jobs_z"]].sum(axis=1)
    absolute=frame[["cpi_abs","ppi_abs","jobs_abs"]].sum(axis=1)
    frame["same_day"]=current.astype(float)
    frame["reaction"]=current*m.m_resp.clip(-1.5,1.5)
    frame["reaction_abs"]=frame.reaction.abs()
    frame["confirm"]=-signed*frame.reaction
    frame["amplify"]=absolute*frame.reaction_abs
    frame["report"]=frame[[k+"_day" for k in KINDS]].max(axis=1)
    frame["known"]=frame[[k+"_known" for k in KINDS]].max(axis=1)
    if not np.isfinite(frame.iloc[:,1:]).all().all(): raise ValueError("Nonfinite daily inputs")
    return frame


def main():
    df,fed=build_ledger()
    files=[BLSDATES,OFFICIAL,SURVEY,CALENDAR,FED,ORIG,MARKET,ROOT/"inputs/prints.csv",
           ROOT/"inputs/fed.csv",ROOT/"inputs/events.csv",ROOT/"weekly/index.csv"]
    for model in SOURCES:
        d=assemble(df,fed,model,record=True)
        f=OUT/("daily.parquet" if model=="weekly" else f"inputs/{model}.parquet")
        common.atomic_parquet(f,d)
        files.append(f)
        print(model,len(d),int(d.report.sum()),int(d.known.sum()),flush=True)
    common.atomic_json(ROOT/"inputs/audit.json",dict(files={p.as_posix():common.sha256_file(p) for p in files}))


if __name__=="__main__":
    main()
