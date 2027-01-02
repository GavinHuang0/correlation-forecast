"""Project old reported earnings dates onto upcoming sessions. No earnings values."""

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_news_audit as news
from scripts.forecast_calendar_audit import stock_effects
from scripts.quant_deterministic_news_training_v4 import common, contract, run_final_comparison

RESULTS = Path("experiments/forecast_review/reports")
LOCAL = Path("outputs/forecast_review/reports")
REPORTS = Path("data/external/alpha-vantage-earnings/reported_earnings.csv")
CALENDAR = Path("data/prices/alpaca/calendar/2016-01-01_2026-06-30.json")
LIVE = ["week13", "week52"]
SHIFTED = ["week17", "week56"]
PRIMARY = [
    ("reports", "base"), ("reports", "placebo"),
    ("stock_reports", "stock_only"), ("with_text", "lexical"),
    ("joint", "stock_lexical"), ("joint", "stock_placebo"),
    ("joint", "stock_reports"), ("joint", "base"), ("stock_reports", "base"),
]
FULL = PRIMARY + [
    ("quarter", "base"), ("year", "base"), ("placebo", "base"),
    ("lexical", "base"), ("stock_only", "base"), ("stock_lexical", "base"),
]


def report_windows(reports, sessions, horizon, *, weeks):
    """Return symbol and start dates whose forecast overlaps an event or its next session.

    weeks=None uses realized report dates for retrospective diagnostics only.
    """
    if horizon not in (1, 5) or sessions.has_duplicates or not sessions.is_monotonic_increasing:
        raise ValueError("Expected distinct increasing sessions and a one- or five-day horizon")
    if weeks is not None and weeks not in (13, 17, 52, 56):
        raise ValueError("Invalid projection")
    origin = pd.DatetimeIndex(reports.reported_date)
    projected = origin if weeks is None else origin + pd.Timedelta(weeks=weeks)
    # The first session on or after a projected date, and one more for after-close releases.
    event = sessions.searchsorted(projected)
    starts = event[:, None] + np.arange(1 - horizon, 2)
    source, offset = np.where(
        (event[:, None] < len(sessions)) & (starts >= 0) & (starts + horizon <= len(sessions))
    )
    dates = sessions[starts[source, offset]]
    if weeks is not None and ((dates - origin[source]) < pd.Timedelta(days=60)).any():
        raise ValueError("Report is less than 60 days old at a forecast origin")
    return pd.MultiIndex.from_arrays([dates, reports.stock.to_numpy()[source]]).unique()


def features(daily, reports, sessions, horizon, *, lexical=True):
    """Raw event flags remain zero for names missing from the report sample."""
    columns = list(contract.PANEL_KEYS) + (news.LEXICAL if lexical else [])
    x = daily[columns].copy()
    keys = pd.MultiIndex.from_frame(x[["forecast_date", "stock"]])
    if not x.forecast_date.isin(sessions).all():
        raise ValueError("Forecast date outside the session calendar")
    for lag in (13, 17, 52, 56):
        windows = report_windows(reports, sessions, horizon, weeks=lag)
        x[f"week{lag}"] = keys.isin(windows).astype(float)
    return x


def models(fixed):
    return {
        "quarter": ["week13"], "year": ["week52"],
        "reports": LIVE, "placebo": SHIFTED, "lexical": news.LEXICAL,
        "with_text": news.LEXICAL + LIVE,
        "stock_only": fixed, "stock_reports": fixed + LIVE,
        "stock_lexical": fixed + news.LEXICAL,
        "joint": fixed + news.LEXICAL + LIVE,
        "stock_placebo": fixed + news.LEXICAL + SHIFTED,
    }


def ex_post(pred, reports, sessions, horizon):
    """After predictions are fixed, assess alignment and realized error on observed dates."""
    frame = pred.loc[pred.stock.isin(reports.stock)]
    keys = pd.MultiIndex.from_frame(frame[["forecast_date", "stock"]])
    realized = keys.isin(report_windows(reports, sessions, horizon, weeks=None))
    error = frame.base - frame.actual_fisher_z
    rows = []
    for label, flag in [
        ("observed", realized), ("outside_observed", ~realized),
        ("quarter", frame.week13.eq(1)), ("year", frame.week52.eq(1)),
        ("either", frame[LIVE].any(axis=1)), ("both", frame[LIVE].all(axis=1)),
        ("placebo_either", frame[SHIFTED].any(axis=1)),
    ]:
        match = (flag & realized).sum()
        rows.append({
            "target": frame.target.iloc[0], "window": label,
            "rows": flag.sum(), "covered_rows": len(frame), "observed_hits": match,
            "precision": match / flag.sum() if flag.sum() else None,
            "recall": match / realized.sum() if realized.sum() else None,
            "base_bias_z": error[flag].mean(),
            "base_rmse_z": np.sqrt(error[flag].pow(2).mean()),
            "joint_rmse_z": np.sqrt((frame.joint[flag] - frame.actual_fisher_z[flag]).pow(2).mean()),
        })
    return rows


def attribution(pred, reports):
    rows = []
    for model, base in [("reports", "base"), ("joint", "stock_lexical"), ("joint", "base")]:
        reference_loss = (pred[base] - pred.actual_fisher_z).pow(2)
        savings = reference_loss - (pred[model] - pred.actual_fisher_z).pow(2)
        for sector, indices in pred.groupby("sector").groups.items():
            group_loss = reference_loss.loc[indices].sum()
            group_delta = savings.loc[indices].sum()
            rows.append({
                "target": pred.target.iloc[0], "model": model, "reference": base,
                "sector": sector,
                "covered": pred.loc[indices, "stock"].drop_duplicates().isin(reports.stock).sum(),
                "mse_gain_pct": 100 * group_delta / group_loss,
                "contribution_pp": 100 * group_delta / reference_loss.sum(),
                "excluding_sector_pct": 100 * (savings.sum() - group_delta)
                / (reference_loss.sum() - group_loss),
            })
    return rows


def earlier_check(routes, reports, sessions):
    """Earlier, unbalanced 2021–2023 folds. Use only the saved quant stream and old reports."""
    results = []
    for route in routes:
        target = route["target"]
        horizon = 1 if target.startswith("t1") else 5
        frame = pd.read_parquet(route["prediction_artifact"], filters=[
            ("target", "=", target), ("model", "=", route["model"]),
            ("forecast_date", "<", pd.Timestamp("2024-01-01")),
        ]).sort_values(news.KEYS).reset_index(drop=True)
        index = sessions.get_indexer(frame.forecast_date)
        if (index < 0).any() or frame.duplicated(news.KEYS).any():
            raise ValueError("Invalid historical forecast date or stock")
        frame["end_date"] = sessions[index + horizon - 1]
        frame["base"] = frame.predicted_fisher_z
        x = features(frame, reports, sessions, horizon, lexical=False)
        tests = []
        for number in range(3, 9):
            fold = f"fold_{number:02d}"
            test = frame.loc[frame.fold.eq(fold)].copy()
            history = frame.loc[frame.fold.lt(fold)]
            if history.end_date.max() >= test.forecast_date.min():
                raise ValueError("Overlapping historical labels")
            for name, cols in [("reports", LIVE), ("placebo", SHIFTED)]:
                beta, _, rank, _ = np.linalg.lstsq(
                    x.loc[history.index, cols], history.actual_fisher_z - history.base, rcond=None
                )
                if rank != len(cols):
                    raise ValueError("Rank-deficient early history")
                test[name] = test.base + x.loc[test.index, cols].to_numpy() @ beta
            tests.append(test)
        pred = pd.concat(tests)
        for base in ["base", "placebo"]:
            losses = pd.DataFrame({
                "candidate_sse": (pred.reports - pred.actual_fisher_z).pow(2),
                "base_sse": (pred[base] - pred.actual_fisher_z).pow(2), "rows": 1,
            })
            daily = losses.groupby([pred.fold, pred.forecast_date]).sum()
            paired = run_final_comparison.paired_bootstrap(daily.reset_index())
            lower, upper = paired["incremental_mse_r2_bootstrap_95pct"]
            folds = daily.groupby("fold").sum()
            sectors = losses.groupby(pred.sector).sum()
            results.append({
                "target": target, "reference": base, "rows": len(pred), "dates": len(daily),
                "covered_rows": pred.stock.isin(reports.stock).sum(),
                "mse_gain_pct": 100 * paired["incremental_mse_r2"],
                "lo_pct": 100 * lower, "hi_pct": 100 * upper,
                "folds_won": int((folds.candidate_sse < folds.base_sse).sum()),
                **(100 * (1 - folds.candidate_sse / folds.base_sse)).to_dict(),
                **(100 * (sectors.base_sse - sectors.candidate_sse) / daily.base_sse.sum())
                .add_suffix("_contribution_pp").to_dict(),
            })
    common.atomic_text(RESULTS / "earlier.csv", pd.DataFrame(results).to_csv(
        index=False, float_format="%.8f", lineterminator="\n"
    ))


def main():
    reports = pd.read_csv(REPORTS, usecols=["symbol", "reported_date"],
                          parse_dates=["reported_date"]).rename(columns={"symbol": "stock"})
    if (reports.duplicated().any() or reports.stock.isna().any()
            or not reports.reported_date.between("2016-01-01", "2026-06-30").all()):
        raise ValueError("Invalid report archive")
    sessions = pd.DatetimeIndex([row["date"] for row in common.load_json(CALENDAR)["sessions"]])
    panel, _ = common.load_panel(common.load_protocol(), "RRES-C6")
    rows, _ = news.read_corpus()
    daily = news.features(panel, rows)
    if not set(reports.stock).issubset(daily.stock) or reports.stock.nunique() != 20:
        raise ValueError("Changed earnings universe")
    routes = common.load_json(news.REGISTRY)["quantitative_models"]
    earlier_check(routes, reports, sessions)
    scores, forecasts, checks, groups = [], [], [], []
    for route in routes:
        target = route["target"]
        horizon = 1 if target.startswith("t1") else 5
        inputs = features(daily, reports, sessions, horizon)
        fixed = stock_effects(inputs)
        frame = news.anchor_frame(route, inputs, panel, daily.forecast_date.unique()[20])
        index = sessions.get_indexer(frame.forecast_date)
        if (index < 0).any() or not (sessions[index + horizon - 1] == frame.end_date).all():
            raise ValueError("Unexpected target horizon")
        pred = news.predict(frame, target, arms=models(fixed))
        pred = pred.merge(inputs[news.KEYS + LIVE + SHIFTED], on=news.KEYS, validate="one_to_one",
                          how="left")
        forecasts.append(pred)
        for subset, cut, pairs, n in [
            ("full", pred, FULL, 30),
            ("covered", pred.loc[pred.stock.isin(reports.stock)], PRIMARY, 20),
            ("later", pred.loc[pred.forecast_date.ge("2024-07-01")], PRIMARY, 30),
            ("ex_energy", pred.loc[pred.sector.ne("Energy")], PRIMARY, 24),
        ]:
            result = news.scores(cut, pairs, stocks_per_day=n)
            result.insert(0, "sample", subset)
            scores.append(result)
            print(result.iloc[[7, 8], :12].to_string(index=False), flush=True)
        checks.extend(ex_post(pred, reports, sessions, horizon))
        groups.extend(attribution(pred, reports))
    for name, frame in [("scores", pd.concat(scores)), ("ex_post", pd.DataFrame(checks)),
                        ("sectors", pd.DataFrame(groups))]:
        common.atomic_text(RESULTS / f"{name}.csv", frame.to_csv(
            index=False, float_format="%.8f", lineterminator="\n"
        ))
    sources = {REPORTS, CALENDAR, news.SOURCE, news.ARTICLES, news.SELECTED, news.REGISTRY,
               contract.PANEL_PATH, *(Path(r["prediction_artifact"]) for r in routes)}
    common.atomic_json(RESULTS / "inputs.json", {
        path.as_posix(): common.sha256_file(path) for path in sorted(sources)
    })
    common.atomic_parquet(LOCAL / "predictions.parquet", pd.concat(forecasts, ignore_index=True))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
