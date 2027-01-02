"""Recreate the four incumbent forecasts including the initial residual calibration history."""
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits

from scripts import industry_forecasts as ind
from scripts.extend_replay import primary, META, CAL, DATE, SEMI
from scripts.forecast_transfer import ROOT as HISTORY, OUT as STORE, csv, common

ROOT, OUT = HISTORY/"shocks", STORE/"shocks"
TARGETS = ind.TARGETS
KEYS = [DATE, "sector", "stock"]
H = CAL.HORIZONS


def reference(t):
    return pd.read_parquet(STORE/f"extension/final/{t}.parquet")


def audit(section, files):
    common.atomic_json(ROOT/section/"audit.json",
                       dict(files={p.as_posix():common.sha256_file(p) for p in files}))


def recreate(t, states, flags):
    name = "control_"+primary(t)
    prior = reference(t)
    old = pd.read_parquet(STORE/f"extension/control/{t}.parquet")
    df, x = CAL.features(t)
    raw = CAL._align(df, old, [name])
    levels, log = ind.calibrate(t, df, x, raw, states)
    p = ind.profile.baseline(t)
    pd.testing.assert_frame_equal(df.loc[df.fold.isin(CAL.TEST),KEYS].reset_index(drop=True), p[KEYS])
    days = ind.market_days(H[t])
    context = days.set_index(DATE)[["vix","vix_change","market_move","market_abs"]]
    frame = p.join(context.rename(columns={"vix_change":"vix_jump"}),on=DATE,validate="m:1")
    frame["baseline"] = levels[name].where(~p.extended,p.baseline)
    sessions = CAL.cal.sessions()
    pred = ind.downstream(t,frame.copy(),sessions,flags,days)
    d = p[ind.META].copy()
    d["incumbent"] = pred
    d["early"] = 0.
    if H[t] == 5:
        pos, ends = (sessions.get_indexer(p[col].iloc[::30]) for col in (DATE,"end_date"))
        err = (frame.actual_fisher_z-frame.baseline).to_numpy().reshape(-1,30)
        eligible = (~p.extended).to_numpy().reshape(-1,30)
        sector = pd.factorize(p.sector.iloc[:30])[0]
        rev = ind.updates.reversal(pos,ends,err,eligible,sector)[0][0].ravel()
        local = ind.residuals.add_compact(frame)[0].compact
        frame["combined"] = frame.baseline+.75*(local-frame.baseline+rev)
        frame["corrected"] = ind.residuals.repeated(frame,"combined")[0]
        d["early"] = ind.early_adjustment(days,frame)
        np.testing.assert_allclose(frame.corrected+d.early,pred,rtol=0,atol=1e-10)
    test = d.loc[d.fold.isin(ind.WINDOWS)].reset_index(drop=True)
    pd.testing.assert_frame_equal(test[ind.META],prior[ind.META],check_exact=True)
    np.testing.assert_allclose(test.incumbent,prior[name],rtol=0,atol=1e-10)
    d.loc[d.fold.isin(ind.WINDOWS),"incumbent"] = prior[name].to_numpy()
    if not d.loc[d.extended,"incumbent"].equals(p.loc[p.extended,"baseline"]):
        raise ValueError("Protected forecast changed")
    if not np.isfinite(d.incumbent).all():
        raise ValueError("Missing incumbent history")
    return d,log


def main():
    states,flags = ind.adaptive.market(),ind.gap_flags()
    logs,files = [],[ind.DATA/"gap_flags.parquet",STORE/"jumps/response.parquet"]
    for t in TARGETS:
        d,log = recreate(t,states,flags)
        logs.extend(log)
        path = OUT/f"reference/{t}.parquet"
        common.atomic_parquet(path,d)
        files.extend([path,STORE/f"extension/final/{t}.parquet",STORE/f"extension/control/{t}.parquet",
                      STORE/f"jumps/market{H[t]}.parquet",STORE/f"protected/{t}.parquet"])
        print(t,len(d),d.incumbent.mean(),d.early.abs().mean(),flush=True)
    csv(ROOT/"reference/fits.csv",logs)
    audit("reference",files)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
