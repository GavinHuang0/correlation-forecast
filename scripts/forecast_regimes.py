"""Experiment 3. Test continuously varying and discrete market conditions against direct forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_evidence as evidence, forecast_components as comp
from scripts.forecast_transfer import ROOT, OUT, KEYS, INDEX, PATHS, common, csv

cal = evidence.cal
STAGE = "regimes"
DIR = OUT / STAGE
MKT = ["m_mean21", "m_change", "m_sd5", "m_pc5"]
SEC = ["excess21", "excess_change", "excess_sd", "excess_pc", "sector_vol", "dispersion"]
VIX = ["vix", "vix_change"]
FIRM = ["specific", "fast_vol", "daily_vol", "lagged_gap"]
PRE = ["preopen", "fund", "missing"]
ALL = [*MKT, *SEC, *VIX, *FIRM]
CROSSES = ["market_specific", "common_ratio", "vol_specific", "vol_sector", "disp_common",
           "earn_market", "earn_risk", "earn_sector", "post_risk"]
CASES = {"market": MKT, "sector_state": SEC, "risk": VIX, "firm": FIRM,
         "pc": ["m_pc5","excess_pc"], "market_sector": MKT+SEC,
         "continuous": ALL, "delayed": ["old_"+c for c in ALL],
         "wrong": MKT + VIX + ["rot_"+c for c in SEC + FIRM],
         "interaction": ALL + CROSSES, "preopen_only": PRE, "full": ALL + PRE + CROSSES,
         "hard": ["high_vix", "high_common", "high_sector", "high_dispersion"],
         "segmented": ALL + ["high_vix","high_sector","stress_firm","stress_change","stress_disp"],
         "strong": ALL, "weak": ALL}
PENALTY = {"strong": 1., "weak": .01}


def base_panel():
    fields = ["vix_lag1","vix_change_lag1","sector_lagged_realized_volatility",
              "lagged_sector_return_dispersion","stock_overnight_return","sector_overnight_return"]
    p = pd.read_parquet(PATHS.panel, columns=[*KEYS,*fields],
                        filters=[("forecast_date", ">=", pd.Timestamp("2022-11-01"))])
    for path in [DIR/"history.parquet", comp.DATA/"history.parquet"]:
        p = p.merge(pd.read_parquet(path), on=KEYS, how="left", validate="1:1")
    p = p.sort_values(KEYS).reset_index(drop=True)
    sessions = cal.cal.sessions()
    if (not p.groupby("forecast_date").size().eq(30).all() or
            not pd.DatetimeIndex(p.forecast_date.unique()).equals(sessions[sessions >= "2022-11-01"])):
        raise ValueError("Need complete sessions for stale controls")
    return p


def state(p, kind):
    """Prepare features on every exchange day before filtering on five-session labels."""
    x = p[KEYS].copy()
    x["vix"] = np.log(p.vix_lag1)
    x["vix_change"] = p.vix_change_lag1
    x["m_mean21"] = p.m_mean21
    x["m_change"] = p.m_mean5-p.m_mean21
    x["m_sd5"] = p.m_sd5
    x["m_pc5"] = p.m_pc5
    x["excess21"] = p.s_mean21-p.m_mean21
    x["excess_change"] = p.s_mean5-p.m_mean5-x.excess21
    x["excess_sd"] = p.s_sd5-p.m_sd5
    x["excess_pc"] = p.s_pc5-p.m_pc5
    x["sector_vol"] = np.log1p(100*p.sector_lagged_realized_volatility)
    x["dispersion"] = np.log1p(100*p.lagged_sector_return_dispersion)
    def moment(field):
        return p[kind+"_"+field]
    x["specific"] = .5*np.log(moment("var5")/moment("ref5"))
    x["fast_vol"] = .5*np.log(moment("var5")/moment("var21"))
    x["daily_vol"] = .5*np.log(moment("var1")/moment("var21"))
    x["lagged_gap"] = np.log1p(1e4*(moment("var1")+moment("ref1")-2*moment("cov1")).clip(lower=0))
    gap = (p.stock_overnight_return-p.sector_overnight_return).abs()
    x["preopen"] = np.log1p(100*gap.fillna(0))
    x["fund"] = np.log1p(100*p.sector_overnight_return.abs().fillna(0))
    x["missing"] = gap.isna().astype(float)
    if not np.isfinite(x[ALL+PRE]).all().all():
        raise ValueError("Unverified regime features")
    for col in SEC+FIRM:
        # Rotate the five sectors, holding the stock's alphabetical position fixed.
        x["rot_"+col] = np.roll(x[col].to_numpy().reshape(-1,5,6), -1, axis=1).ravel()
    x = pd.concat([x,x.groupby("stock")[ALL].shift(20).add_prefix("old_")],axis=1)
    return x


def fold_features(f, ctl, train):
    """Thresholds and scalers are always estimated from the fit sample."""
    val = f.drop(columns=KEYS).copy()
    for label, col in [("vix","vix"),("common","m_mean21"),("sector","excess21"),("dispersion","dispersion")]:
        val["high_"+label] = val[col].gt(val.loc[train,col].quantile(.8)).astype(float)
    mu, sd = val.loc[train].mean(), val.loc[train].std(ddof=0).replace(0,1.)
    z = ((val-mu)/sd).clip(-5.,5.)
    z["market_specific"] = z.m_mean21*z.specific
    z["common_ratio"] = z.m_pc5*z.fast_vol
    z["vol_specific"] = z.vix*z.specific
    z["vol_sector"] = z.vix*z.excess_change
    z["disp_common"] = z.dispersion*z.m_change
    z["earn_market"] = ctl.event*z.m_mean21
    z["earn_risk"] = ctl.event*z.specific
    z["earn_sector"] = ctl.event*z.excess21
    z["post_risk"] = ctl.day1*z.daily_vol
    z["stress_firm"] = val.high_vix*z.specific
    z["stress_change"] = val.high_vix*z.excess_change
    z["stress_disp"] = val.high_sector*z.dispersion
    return z


def estimates(controls, z, residual, train, test, cases=CASES):
    """Partial out the unpenalized earnings/stock design, then shrink only added features."""
    covariates = controls.to_numpy(dtype=float)
    y = residual.to_numpy(dtype=float)
    features = z.to_numpy(dtype=float)
    if not np.isfinite(features).all():
        raise ValueError("Regime feature gap")
    yx = np.column_stack((y,features))
    beta, _, rank, _ = np.linalg.lstsq(covariates[train], yx[train], rcond=None)
    if rank != covariates.shape[1]:
        raise ValueError("Singular calendar design")
    projection = covariates @ beta
    partial = features - projection[:,1:]
    past = y[train] - projection[train,0]
    offsets = {"anchor_joint":projection[test,0]}
    for name, cols in cases.items():
        idx = z.columns.get_indexer(cols)
        if (idx<0).any():
            raise ValueError("Missing predictor")
        design = partial[train][:,idx]
        reg = PENALTY.get(name,.1)*len(design)*np.eye(len(cols))
        slopes = np.linalg.solve(design.T @ design+reg, design.T @ past)
        offsets[name] = offsets["anchor_joint"]+partial[test][:,idx] @ slopes
    return offsets


def predict(panel,t):
    df, x = cal.features(t)
    frozen = comp.benchmark(t)
    raw = cal._align(df, frozen, ["anchor"]).anchor
    conditions = state(panel, t.split("_")[1])
    aligned = df[KEYS].merge(conditions,on=KEYS,how="left",validate="1:1")
    if not df[KEYS].equals(aligned[KEYS]):
        raise ValueError("Unmatched regime controls")
    _, variants = cal._design(cal.HORIZONS[t])
    controls = x[variants["joint"]]
    parts = []
    for fold in cal.TEST:
        train = df.fold.lt(fold).to_numpy()
        test = df.fold.eq(fold).to_numpy()
        if df.loc[train,"end_date"].max() >= df.loc[test,"forecast_date"].min():
            raise ValueError("Immature labels")
        z = fold_features(aligned,x,train)
        values = estimates(controls,z,df.actual_fisher_z-raw,train,test)
        parts.append(pd.DataFrame(values,index=df.index[test]).add(raw[test],axis=0))
    offsets = pd.concat(parts).reset_index(drop=True)
    p = cal.calibrate(t, frozen, ["anchor"])[cal.OUTPUT_COLS].copy()
    p["stress"] = np.exp(aligned.loc[df.fold.isin(cal.TEST),"vix"].to_numpy()) >= 25-1e-10
    p = pd.concat([p,offsets],axis=1)
    comp.verify_benchmark(t,p)
    return p


def main():
    panel = base_panel()
    for t in comp.TARGETS:
        p = predict(panel,t)
        pairs = [(m,"anchor_joint") for m in CASES]
        groups = {"primary":[("continuous","anchor_joint"),("continuous","delayed")],
                  "regimes":pairs, "contrasts":[("continuous","wrong"),("interaction","continuous"),
                     ("full","interaction"),("full","preopen_only"),("segmented","continuous"),
                     ("continuous","market_sector"),("continuous","firm"),("hard","risk")],
                  "previous":[(m,"prior") for m in CASES], "active":[(m,"active") for m in CASES]}
        menu = ["anchor_joint", *[m for m in CASES if m not in ("wrong","delayed")]]
        evidence.record(STAGE,t,p,groups,pairs,menu)
    inputs = [DIR/"history.parquet",comp.DATA/"history.parquet",PATHS.panel,
              *[OUT/"transfer"/f"{t}.parquet" for t in evidence.TARGETS],cal.PEER_CORE]
    common.atomic_json(ROOT/STAGE/"inputs.json",{p.as_posix():common.sha256_file(p) for p in inputs})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
