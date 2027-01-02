"""Pre-open breadth and relative shocks as corrections to frozen forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import build_additional_quant_features as bars, protected_calibration as study
from scripts import component_history as history, transfer_history as sessions
from scripts.forecast_evidence import weights
from scripts.forecast_transfer import INDEX, KEYS, PATHS, ROOT, OUT, common, csv

RESULTS = ROOT / "residuals/breadth"
OUTPUT = OUT / "residuals/breadth"
GLOBAL = ["direction", "common_move", "diffusion"]
LOCAL = ["peer_direction", "peer_move", "peer_diffusion", "specific"]
ALL = GLOBAL + LOCAL
MODELS = {"breadth_joint": ALL, "breadth_common": GLOBAL, "breadth_local": LOCAL,
          "breadth_stale": ["old_" + k for k in ALL]}
PENALTY = .1
DELAY = 20


def checked_paths(paths):
    for path in paths:
        manifest = common.load_json(path.with_suffix("").with_suffix(".manifest.json"))
        if (manifest["status"] != "complete" or manifest["request"]["timeframe"] != "15Min"
                or manifest["request"]["adjustment"] != "all"
                or manifest["csv_sha256"] != common.sha256_file(path)):
            raise ValueError(f"Unexpected 15-minute input {path}")
    return bars.snapshot_digest(paths)


def clock(frame):
    et = frame.timestamp_utc.dt.tz_convert("America/New_York").dt.tz_localize(None)
    if (not et.dt.normalize().eq(frame.trade_date).all()
            or not et.dt.strftime("%H:%M:%S").eq(frame.bar_start_et).all()
            or et.dt.minute.mod(15).ne(0).any() or et.dt.second.ne(0).any()
            or not np.isfinite(frame.close).all() or (frame.close <= 0).any()):
        raise ValueError("Unverified bar timestamps or closing marks")
    return et.dt.hour*60 + et.dt.minute


def preopen(pm):
    """Only bars ending by 08:45 ET. The 09:00 column is a reconciliation check."""
    minute = clock(pm)
    if (minute < 240).any() or (minute + 15 > 540).any():
        raise ValueError("Unexpected premarket bar")
    keys = ["trade_date", "symbol"]
    def last(df):
        return df.sort_values("timestamp_utc").groupby(keys).close.last()
    return pd.DataFrame({"close0845": last(pm[minute + 15 <= 525]), "close0900": last(pm)})


def inputs():
    cal = bars.DEFAULT_CALENDAR
    grid = sessions.session_bounds(sessions.price.load_calendar_records(cal))
    dates = grid.index[grid.index.searchsorted("2024-01-01")-DELAY:]
    fields = KEYS + ["asof_session", "stock_overnight_return"]
    panel = pd.read_parquet(PATHS.panel, columns=fields, filters=[("forecast_date",">=",dates[0])])
    panel = panel.sort_values(KEYS).reset_index(drop=True)
    original = pd.read_parquet(history.OUTPUT, columns=[*KEYS,"etf_var21"])
    panel = panel.merge(original, on=KEYS, how="left", validate="1:1")
    pos = grid.index.get_indexer(panel.forecast_date)
    if (not pd.DatetimeIndex(panel.forecast_date.unique()).equals(dates)
            or not panel.groupby("forecast_date").stock.nunique().eq(30).all()
            or not panel.groupby(["forecast_date","sector"]).size().eq(6).all()
            or not panel.asof_session.eq(grid.index[pos-1]).all()
            or not panel.etf_var21.gt(0).all()):
        raise ValueError("Unbalanced or untimely pre-open panel")
    pm_files = [bars.DEFAULT_EXTENDED_DIR / "premarket" / str(d.year) / (d.strftime("%Y-%m-%d")+".csv.gz")
                for d in dates]
    regular_files = sorted(path for symbol in panel.stock.unique()
                           for path in (bars.DEFAULT_REGULAR_DIR / symbol).glob("*.csv.gz")
                           if panel.asof_session.min().year <= int(path.name[:4]) <= dates[-1].year)
    audit = {"premarket_digest": checked_paths(pm_files), "regular_digest": checked_paths(regular_files)}
    pm = bars.read_bar_files(pm_files)
    marks = preopen(pm)
    rth = bars.read_bar_files(regular_files)
    clock(rth)
    at_close = rth.bar_start_et.eq(rth.trade_date.map(grid.final))
    prior = rth.loc[at_close].set_index(["trade_date", "symbol"]).close
    last = prior.reindex(pd.MultiIndex.from_frame(panel[["asof_session", "stock"]])).to_numpy()
    if not np.isfinite(last).all():
        raise ValueError("Missing prior session close")
    pm_aligned = marks.reindex(pd.MultiIndex.from_frame(panel[["forecast_date","stock"]]))
    diff = pm_aligned.close0900.to_numpy()/last-1
    replay = panel.stock_overnight_return.to_numpy()
    np.testing.assert_allclose(diff, replay, equal_nan=True, atol=1e-10, rtol=0.)
    panel["move"] = np.log(pm_aligned.close0845.to_numpy()/last)/np.sqrt(panel.etf_var21)
    recent = panel[panel.forecast_date >= "2024-01-01"]
    audit.update(premarket_days=len(pm_files), rows=len(recent),
                 missing_0845=int(recent.move.isna().sum()),
                 min_available=int(recent.groupby("forecast_date").move.count().min()),
                 max_abs_reconciliation_error=float(np.nanmax(np.abs(diff-replay))))
    return panel, audit


def signals(panel):
    """Standardized gaps in the whole market and among other stocks in each sector."""
    if panel.duplicated(["stock","forecast_date"]).any() or not panel.forecast_date.is_monotonic_increasing:
        raise ValueError("Need complete chronologically ordered rows")
    x = panel[KEYS].copy()
    gap = panel.move.clip(-5., 5.)
    date = x.forecast_date
    broad = gap.groupby(date).transform("mean")
    direction = np.sign(gap).groupby(date).transform("mean").abs()
    variance = gap.groupby(date).transform("var", ddof=0)
    x["direction"] = direction
    x["common_move"] = np.log1p(broad.abs())
    x["diffusion"] = np.log1p(np.sqrt(variance))
    groups = [date, x.sector]
    count = gap.groupby(groups).transform("count") - gap.notna().astype(int)
    def peer_mean(values):
        sums = values.groupby(groups).transform("sum") - values.fillna(0.)
        return sums/count.where(count>=2)
    center = peer_mean(gap)
    sigma = np.sqrt((peer_mean(gap**2)-center**2).clip(lower=0.))
    x["peer_direction"] = peer_mean(np.sign(gap)).abs()-direction
    x["peer_move"] = np.log1p(center.abs())-x.common_move
    x["peer_diffusion"] = np.log1p(sigma)-x.diffusion
    x["specific"] = np.log1p((gap-center).abs())
    old = x.groupby("stock")[ALL].shift(DELAY).add_prefix("old_")
    return pd.concat([x,old], axis=1)


def corrections(train, test, residual):
    """Standardize within the fit, impute standardized missing values to zero, no intercept."""
    mu, scale = train.mean(), train.std(ddof=0).replace(0., 1.)
    if mu.isna().any():
        raise ValueError("No data for pre-open feature")
    def scaled(data):
        return ((data-mu)/scale).clip(-5., 5.).fillna(0.).to_numpy()
    x = scaled(train)
    y = np.asarray(residual)
    slopes = np.linalg.solve(x.T @ x + PENALTY*len(y)*np.eye(x.shape[1]), x.T @ (y-y.mean()))
    return scaled(test) @ slopes, slopes


def predict(p, x, baseline):
    q = p[INDEX].copy()
    q["baseline"] = p[baseline]
    matrix = p[KEYS].merge(x, on=KEYS, how="left", validate="1:1", indicator=True)
    if not matrix._merge.eq("both").all() or not matrix[KEYS].equals(p[KEYS]):
        raise ValueError("Signal panel changed")
    records = []
    for name in MODELS:
        q[name] = q.baseline
    for fold in study.cal.TEST[1:]:
        train = p.fold.lt(fold) & ~p.extended
        test = p.fold.eq(fold) & ~p.extended
        if not p.end_date[train].max() < p.forecast_date[p.fold.eq(fold)].min():
            raise ValueError("Immature pre-open residuals")
        residual = p.loc[train,"actual_fisher_z"] - q.loc[train,"baseline"]
        for name, cols in MODELS.items():
            effect, beta = corrections(matrix.loc[train,cols], matrix.loc[test,cols], residual)
            q.loc[test,name] += effect
            records.append(dict(target=p.target.iloc[0], model=name, fold=fold, train=train.sum(),
                                test=test.sum(), last_label=p.end_date[train].max(),
                                first_test=p.forecast_date[p.fold.eq(fold)].min(),
                                **dict(zip(cols,beta))))
    locked = p.extended | p.fold.eq(study.cal.TEST[0])
    for name in MODELS:
        np.testing.assert_array_equal(q.loc[locked,name], q.loc[locked,"baseline"])
    if not np.isfinite(q[list(MODELS)].to_numpy()).all():
        raise ValueError("Incomplete forecast")
    return q, records


def conditions(p, x, q):
    """Follow-up splits of live predictions, keeping zero-eligible days in the bootstrap."""
    matrix = p[KEYS].merge(x, on=KEYS, how="left", validate="1:1")
    later = p.fold.ne(study.cal.TEST[0])
    dates = p.loc[later, "forecast_date"]
    sizes = tuple(p[later].groupby("fold").forecast_date.nunique())
    bootstrap = weights(sizes)
    active = later & ~p.extended
    subsets = {"unprotected": active, "aligned": active & matrix.direction.ge(.6),
               "mixed": active & matrix.direction.lt(.6),
               "specific_high": active & matrix.specific.ge(np.log(2)),
               "specific_low": active & matrix.specific.lt(np.log(2)),
               "specific_missing": active & matrix.specific.isna()}
    scores = []
    for sample, mask in subsets.items():
        errors = q[["baseline","breadth_joint"]].sub(p.actual_fisher_z, axis=0)
        loss = errors.pow(2).mul(mask, axis=0)
        daily = loss.loc[later].groupby(dates).sum()
        draws = bootstrap @ daily.to_numpy()
        if (draws[:, 0] <= 0).any():
            raise ValueError("No eligible premarket examples in resample")
        low, high = np.quantile(100*(1-draws[:,1]/draws[:,0]), [.025,.975])
        total = loss.sum()
        gain = 100*(1-total.breadth_joint/total.baseline)
        saved = 100*(total.baseline-total.breadth_joint)/errors.baseline[later].pow(2).sum()
        folds = loss.loc[later].groupby(p.fold[later]).sum()
        excluded = total - loss.loc[later].groupby(p.sector[later]).sum()
        omit_sector = 100*(1-excluded.breadth_joint/excluded.baseline)
        scores.append(dict(target=p.target.iloc[0], sample=sample, rows=mask.sum(),
                           dates=p.forecast_date[mask].nunique(), gain=gain, lo=low, hi=high,
                           baseline_bias=errors.baseline[mask].mean(), bias=errors.breadth_joint[mask].mean(),
                           contribution_pp=saved, min_without_sector=omit_sector.min(),
                           max_without_sector=omit_sector.max(),
                           **(100*(1-folds.breadth_joint/folds.baseline)).to_dict()))
    return scores


def main():
    panel, audit = inputs()
    x = signals(panel)
    files = [PATHS.panel, history.OUTPUT, bars.DEFAULT_CALENDAR]
    signatures = common.load_json(study.RESULTS / "audit.json")["output_sha256"]
    records, scores = [], []
    for target in study.TARGETS:
        path = study.OUTPUT / f"{target}.parquet"
        files.append(path)
        if common.sha256_file(path) != signatures[path.as_posix()]:
            raise ValueError(f"Changed baseline for {target}")
        p = pd.read_parquet(path)
        baseline = "extended_"+study.primary(target) if target.endswith("_etf") else study.BASE
        q, audit_rows = predict(p, x, baseline)
        records.extend(audit_rows)
        scores.extend(conditions(p, x, q))
        common.atomic_parquet(OUTPUT / f"{target}.parquet", q)
        print(target, len(p), flush=True)
    audit.update(inputs={p.as_posix(): common.sha256_file(p) for p in files},
                 penalty=PENALTY, stale_sessions=DELAY, latest_close_et="08:45")
    common.atomic_json(RESULTS / "audit.json", audit)
    csv(RESULTS / "training.csv", records)
    csv(RESULTS / "conditions.csv", scores)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
