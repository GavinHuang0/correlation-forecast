"""Residual diagnostics on the four previous research candidates."""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import protected_calibration as protect
from scripts.forecast_transfer import PATHS, OUT, ROOT, INDEX, KEYS, common, csv
from scripts.forecast_evidence import simultaneous, weights

RESULTS = ROOT / "residuals"
OUTPUT = OUT / "residuals"
TARGETS = protect.TARGETS
FOLDS = protect.cal.TEST
BASES = {"t1_etf":"extended_recent126", "t2_etf":"extended_both_recent",
         "t1_loo":"anchor_joint", "t2_loo":"anchor_joint"}
DATES = ["forecast_date"]
MARKET = ["vix", "vix_jump", "market_move", "market_abs", "common", "breadth", "market_speed"]
LOCAL = ["speed", "relative", "surge", "activity", "relative_move", "dispersion"]
RISK = MARKET + LOCAL


def sources():
    panel = common.load_json(ROOT / "regimes/inputs.json")
    models = common.load_json(protect.RESULTS / "audit.json")["output_sha256"]
    paths = [PATHS.panel, OUT/"components/history.parquet", OUT/"regimes/history.parquet",
             *[protect.OUTPUT / f"{t}.parquet" for t in TARGETS]]
    expected = {**panel, **models}
    for path in paths:
        if common.sha256_file(path) != expected[path.as_posix()]:
            raise ValueError(f"Input changed {path}")
    return {p.as_posix():expected[p.as_posix()] for p in paths}


def baseline(target):
    p = pd.read_parquet(protect.OUTPUT / f"{target}.parquet")
    if (not p.target.eq(target).all() or p.duplicated(INDEX).any() or
            not p.forecast_date.is_monotonic_increasing or not p.groupby("forecast_date").size().eq(30).all()
            or not p.groupby(["forecast_date","sector"]).size().eq(6).all()
            or not p.fold.is_monotonic_increasing or tuple(p.fold.unique()) != FOLDS):
        raise ValueError("Invalid previous forecasts")
    sessions = protect.cal.cal.sessions()
    pos = sessions.get_indexer(p.forecast_date)
    if ((pos < 0).any() or p.end_date.max() > protect.cal.ex.LIMIT or
            not np.array_equal(pos + protect.cal.HORIZONS[target] - 1, sessions.get_indexer(p.end_date))):
        raise ValueError("Invalid outcome dates")
    p["baseline"] = p[BASES[target]]
    np.testing.assert_array_equal(p.baseline[p.extended], p.anchor_joint[p.extended])
    return p[[*INDEX, "target", "end_date", "baseline", "actual_fisher_z", "actual_correlation",
              "extended", "event", "post", "peer_count"]].copy()


def ranked(p, values):
    """Trailing within-ticker distribution, including the last completed observation."""
    return values.groupby(p.stock).transform(lambda s: s.rolling(252, min_periods=252).rank(pct=True))


def context():
    fields = ["asof_session","vix_lag1","vix_change_lag1","history_etf_stock_rth_log_return_lag1",
              "lagged_relative_daily_volume_20d","lagged_sector_return_dispersion",
              "stock_minus_sector_overnight_return","fomc_decision_day"]
    p = pd.read_parquet(PATHS.panel, columns=[*KEYS,*fields],
                        filters=[("forecast_date",">=",pd.Timestamp("2022-11-01"))])
    for name, cols in [("components",["etf_var1","etf_var5","etf_var21","etf_ref5"]),
                       ("regimes",["m_mean5","m_mean21","s_mean5","m_sd5"])]:
        other = pd.read_parquet(OUT/name/"history.parquet", columns=[*KEYS, *cols])
        p = p.merge(other, on=KEYS, how="left", validate="1:1")
    p = p.sort_values(KEYS).reset_index(drop=True)
    sessions = protect.cal.cal.sessions()
    first = sessions.searchsorted("2022-11-01")
    if (not p.groupby("forecast_date").size().eq(30).all()
            or not pd.DatetimeIndex(p.forecast_date.unique()).equals(sessions[first:])
            or not np.array_equal(p.asof_session, sessions[first-1:-1].repeat(30))):
        raise ValueError("Check full prior exchange sessions")
    g = p.groupby("forecast_date")
    daily = p.history_etf_stock_rth_log_return_lag1
    p["move"] = daily
    p["market_move"] = g.move.transform("mean")
    p["market_abs"] = p.market_move.abs()
    p["breadth"] = daily.gt(0).groupby(p.forecast_date).transform("mean") - .5
    p["vix"] = np.log(p.vix_lag1)
    p["vix_jump"] = p.vix_change_lag1
    p["common"] = p.m_mean5
    p["stock_vol"] = np.sqrt(p.etf_var5)
    p["speed"] = .5*np.log(p.etf_var5 / p.etf_var21)
    p["market_speed"] = g.speed.transform("median")
    p["surge"] = .5*np.log(p.etf_var1 / p.etf_var21)
    p["relative"] = .5*np.log(p.etf_var5 / p.etf_ref5)
    p["activity"] = np.log1p(p.lagged_relative_daily_volume_20d)
    p["relative_move"] = (daily - p.groupby(["forecast_date","sector"]).move.transform("mean")).abs()
    p["dispersion"] = np.log1p(100*p.lagged_sector_return_dispersion)
    for src in ["stock_vol","common","dispersion","relative","s_mean5"]:
        p[src+"_rank"] = ranked(p, p[src])
    delayed = p.groupby("stock")[RISK].shift(20).add_prefix("stale_")
    return pd.concat([p, delayed], axis=1)


def groups(p):
    """Regimes known at forecast time. The gap and calendar are descriptive only."""
    def bands(series, low=.2, high=.8):
        return np.select([series.le(low),series.gt(high)],["bottom","top"],default="middle")
    v, j, m = p.vix_lag1, p.vix_jump, p.market_move
    gap = p.stock_minus_sector_overnight_return
    return dict(all=np.full(len(p), "all"), stock=p.stock, sector=p.sector,
                earnings=np.where(p.extended,"protected","open"),
                vix=np.select([v.lt(15),v.lt(20),v.lt(25)],["below15","15_20","20_25"],default="25plus"),
                jump=np.select([j.le(-2),j.ge(2)],["fall2","rise2"],default="steady"),
                direction=np.select([m.le(-.01),m.ge(.01)],["down1","up1"],default="middle"),
                stock_vol=bands(p.stock_vol_rank), relative_vol=bands(p.relative_rank),
                common=bands(p.common_rank), sector_common=bands(p.s_mean5_rank),
                dispersion=bands(p.dispersion_rank), forecast=bands(np.tanh(p.baseline),.4,.8),
                premarket_gap=np.select([gap.isna(),gap.abs().ge(.02)],["missing","large"],default="small"),
                fed=np.where(p.fomc_decision_day.eq(1),"decision","other"),
                phase=p.fold)


def prepare(t, ctx):
    p = baseline(t)
    other = baseline(t[:3]+("loo" if t.endswith("etf") else "etf"))
    if not p[INDEX].equals(other[INDEX]) or not p.extended.equals(other.extended):
        raise ValueError("Mismatch between sector proxies")
    p["other"] = other.baseline
    d = p.merge(ctx, on=KEYS, how="left", validate="1:1")
    cols = ["baseline","other",*RISK,*["stale_"+x for x in RISK],
            "common_rank","stock_vol_rank","relative_rank","dispersion_rank","s_mean5_rank"]
    if not p[INDEX].equals(d[INDEX]) or not np.isfinite(d[cols]).all().all():
        raise ValueError("Mismatched or incomplete market conditions")
    return d


def ratio(num, denom):
    return np.divide(num, denom, out=np.full_like(num, np.nan, dtype=float), where=denom>0)


def profile(p):
    """Preserve all dates for within-half block resampling, including empty group dates."""
    target = p.target.iat[0]
    fold_sizes = tuple(p.groupby("fold").forecast_date.nunique())
    w = weights(fold_sizes)
    records = []
    for kind, vals in groups(p).items():
        mask = pd.get_dummies(pd.Series(vals),dtype=float)
        counts = mask.to_numpy().reshape(-1,30,len(mask.columns)).sum(1)
        denom = counts.sum(0)
        support = w @ counts
        for scale, estimate, actual in [("z",p.baseline,p.actual_fisher_z),
                                        ("rho",np.tanh(p.baseline),p.actual_correlation)]:
            e = (estimate-actual).to_numpy()
            def daily(x):
                return (mask.to_numpy()*x[:, None]).reshape(-1,30,len(mask.columns)).sum(1)
            err, loss = daily(e), daily(e**2)
            bias = err.sum(0)/denom
            sse = loss.sum(0)
            draws = ratio(w @ err, support)
            mse = sse/denom
            lo, hi = np.nanquantile(draws,[.025,.975],axis=0)
            complete = np.isfinite(draws).all(axis=1)
            left, right = simultaneous(bias, draws[complete]) if complete.sum() >= 1800 else (bias*np.nan,)*2
            by_half = ratio(np.add.reduceat(err,np.r_[0,np.cumsum(fold_sizes)[:-1]],axis=0),
                            np.add.reduceat(counts,np.r_[0,np.cumsum(fold_sizes)[:-1]],axis=0))
            records.append(pd.DataFrame(dict(target=target, scale=scale, group=kind, value=mask.columns,
                    rows=denom.astype(int), dates=(counts>0).sum(0), mean_forecast=daily(estimate.to_numpy()).sum(0)/denom,
                    mean_actual=daily(actual.to_numpy()).sum(0)/denom, bias=bias, lo=lo, hi=hi,
                    family_lo=left, family_hi=right, draws=np.isfinite(draws).sum(axis=0),
                    mae=daily(abs(e)).sum(0)/denom, rmse=np.sqrt(mse),
                    loss_share=100*sse/sse.sum(), mse_vs_total=mse/(sse.sum()/len(e)),
                    constant_bias_pct=100*bias**2/mse, positive_halves=(by_half>0).sum(0),
                    negative_halves=(by_half<0).sum(0))))
    return pd.concat(records,ignore_index=True)


def main():
    files = sources()
    ctx = context()
    diagnostics = []
    for t in TARGETS:
        p = prepare(t,ctx)
        stats = profile(p)
        diagnostics.append(stats)
        print(t, stats.query("scale=='z' and group=='all'")[["bias","rmse"]].to_numpy(),flush=True)
    csv(RESULTS/"profile.csv",pd.concat(diagnostics,ignore_index=True))
    common.atomic_json(RESULTS/"inputs.json", files)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
