"""Join only older eligible rows to the immutable original panel."""
import json
import numpy as np
import pandas as pd
from scripts.extend_fit import ROOT,OUT,START,END,DATE,SEMI,PANEL,ft,ex,csv,common
from scripts.correlation_training import build_modeling_panel as schema

CORE=OUT/"core/dense.parquet"
EXTRA=OUT/"core/semiconductor_loo.parquet"
CONTEXT=OUT/"context/features.parquet"
CALENDAR=OUT/"core/calendar.json"


def merge_older(regular,additional,context,old):
    earlier=regular.loc[regular[DATE]<START].assign(loo_only=False)
    if additional[DATE].ge(START).any() or not additional.sector.eq(SEMI).all():
        raise ValueError("Unexpected extra LOO rows")
    pieces=[earlier]+([additional.assign(loo_only=True)] if len(additional) else [])
    extra=pd.concat(pieces,ignore_index=True)
    if extra.duplicated(ft.KEYS).any():
        raise ValueError("Duplicate historical row")
    keep=context.drop(columns=["benchmark","bea_release_day","asof_session"],errors="ignore")
    older=extra.merge(keep,on=ft.KEYS,how="left",validate="1:1",indicator=True)
    if not older._merge.eq("both").all():
        raise ValueError("Missing historical context")
    older=older.drop(columns="_merge")
    flag=older.pop("loo_only")
    if set(older)!=set(old):
        raise ValueError(f"Panel mismatch {set(older)^set(old)}")
    older=older[old.columns].astype(old.dtypes).copy().assign(loo_only=flag)
    result=pd.concat([older,old.assign(loo_only=False)],ignore_index=True)
    result=result.sort_values(ft.KEYS).reset_index(drop=True)
    ft.core.validate_panel_information_set(result)
    pd.testing.assert_frame_equal(result.loc[result[DATE]>=START,old.columns].reset_index(drop=True),
                                  old,check_exact=True)
    return result


def check_grid(p,sessions):
    pos=sessions.get_indexer(p[DATE])
    if (pos<501).any() or not np.array_equal(p.asof_session,sessions[pos-1]):
        raise ValueError("Warm-up or input timing failure")
    if p[DATE].max()>END or not p.stock.nunique()==30:
        raise ValueError("Training boundary changed")
    if p.loc[~p.loo_only,schema.ETF_PAIR_FEATURES+schema.SECTOR_STATE_FEATURES].isna().any().any():
        raise ValueError("Incomplete core")
    if p.loc[p.loo_only,schema.LOO_PAIR_FEATURES+schema.SECTOR_STATE_FEATURES].isna().any().any():
        raise ValueError("Incomplete peer-only core")
    for h in ("t1","t2"):
        a,b=(p[f"target_{k}_{h}_fisher_z"] for k in ("etf","loo"))
        if not a.isna().equals(b.isna()):
            raise ValueError("LOO/ETF mismatch")
    for k in ("etf","loo"):
        legal=p[f"target_{k}_t2_fisher_z"].notna()
        ends=sessions.get_indexer(p.loc[legal,f"target_{k}_t2_end_date"])
        if not np.array_equal(ends,pos[legal]+4):
            raise ValueError("Incorrect target span")
        for length,name in [(1,"d"),(5,"w"),(21,"m")]:
            np.testing.assert_allclose(p[f"{k}_r{length}"],p[f"{k}_rth_rc_{name}"],
                                       rtol=0,atol=1e-10,equal_nan=True)


def run():
    old=ex.panel(controls=True)
    p=merge_older(pd.read_parquet(CORE),pd.read_parquet(EXTRA),pd.read_parquet(CONTEXT),old)
    dates=pd.DatetimeIndex([row["date"] for row in json.loads(CALENDAR.read_bytes())["sessions"]])
    check_grid(p,dates)
    if p.loc[p[DATE]<START,schema.EXTENDED_FEATURES[-3:]].to_numpy().any():
        raise ValueError("Unexpected extended-hours availability")
    paths=[ft.PATHS.panel,ft.hist.OUTPUT,CORE,EXTRA,CONTEXT,CALENDAR]
    coverage,profile=[],[]
    older=p[DATE]<START
    for spec in ft.core.target_specs():
        t=spec.name
        valid=p[spec.persistence_column].notna()&p[spec.response_column].notna()
        eligible=valid&older
        groups=p.loc[eligible].groupby(["sector","loo_only",p.loc[eligible,DATE].dt.year.rename("year")])
        for (sector,only,year),g in groups:
            if only and t.endswith("etf"):
                continue
            coverage.append(dict(target=t,sector=sector,loo_only=only,year=year,labels=len(g),
                               first=g[DATE].min(),last=g[DATE].max(),dates=g[DATE].nunique(),
                               firms=g.stock.nunique(),min_per_stock=g.groupby("stock").size().min(),
                               max_per_stock=g.groupby("stock").size().max()))
        z,cols,regular=ft.matrices(p,spec)["brief"]
        ft.core.validate_feature_columns(cols)
        if len(cols)!=59 or len(regular)!=25 or np.isinf(z[cols].to_numpy(float)).any():
            raise ValueError("Invalid quantitative inputs")
        for label,mask in [("2013_feed",eligible&~p.loo_only&p[DATE].lt("2016-01-01")),
                           ("transition",eligible&~p.loo_only&p[DATE].ge("2016-01-01")),
                           ("prior",valid&~older&p[DATE].lt("2020-01-01")),
                           ("extra_loo",eligible&p.loo_only&t.endswith("loo"))]:
            if not mask.any():
                continue
            f=z.loc[mask,cols]
            part=pd.DataFrame(dict(target=t,period=label,feature=cols,rows=len(f),
                            present=f.count().to_numpy(),mean=f.mean().to_numpy(),
                            std=f.std().to_numpy(),missing=f.isna().mean().to_numpy()))
            profile.append(part)
    csv(ROOT/"panel/inputs.csv",pd.concat(profile,ignore_index=True))
    csv(ROOT/"panel/coverage.csv",coverage)
    common.atomic_parquet(PANEL,p)
    paths.append(PANEL)
    meta=dict(rows=len(p),original=len(old),first=p[DATE].min().date().isoformat(),extra_loo=int(p.loo_only.sum()),
              files={x.as_posix():common.sha256_file(x) for x in paths})
    common.atomic_json(ROOT/"panel/audit.json",meta)
    print(meta["first"],len(p),len(old),int(p.loo_only.sum()))
    print(pd.DataFrame(coverage).groupby(["sector","loo_only","target"]).labels.sum().unstack())


if __name__=="__main__":
    run()
