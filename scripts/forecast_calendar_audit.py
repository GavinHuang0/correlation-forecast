"""Estimate quarterly earnings seasonality from strictly earlier news windows."""

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_news_audit as news
from scripts.quant_deterministic_news_training_v4 import common, contract

RESULTS = Path("experiments/forecast_review/calendar")
LOCAL = Path("outputs/forecast_review/calendar")
WINDOW = pd.Timedelta(days=3)
PLACEBO_WEEKS = 4
COMPARISONS = [
    ("calendar", "base"), ("lexical", "base"), ("combined", "base"),
    ("combined", "lexical"), ("combined", "placebo"), ("combined", "wrong"),
    ("stock_only", "base"), ("stock_calendar", "stock_only"),
    ("stock_combined", "stock_lexical"), ("stock_combined", "stock_placebo"),
    ("stock_lexical", "base"), ("stock_lexical", "stock_only"),
    ("stock_lexical", "stock_stale"), ("stock_lexical", "stock_wrong"),
]


def lag_window(index: pd.DatetimeIndex, horizon: int, weeks: int) -> tuple[np.ndarray, np.ndarray]:
    """Positions of historical sessions projecting into each forecast window."""
    if horizon not in (1, 5) or not index.is_monotonic_increasing or index.has_duplicates:
        raise ValueError("Expected ordered, distinct sessions and a one- or five-day horizon")
    first = index - pd.Timedelta(weeks=weeks)
    last = first + pd.offsets.BDay(horizon - 1) if horizon > 1 else first
    if (last + WINDOW >= index).any():
        raise ValueError("Historical news windows must end before each forecast")
    return index.searchsorted(first - WINDOW), index.searchsorted(last + WINDOW, side="right")


def calendar_features(daily: pd.DataFrame, rows: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Project the stock's old pre-cutoff article weights into the same seasonal window."""
    frame = daily[[
        *contract.PANEL_KEYS, *news.LEXICAL, *news.ARMS["stale20"], *news.ARMS["wrong_stock"]
    ]].copy()
    hits = rows.loc[rows.selected & rows.visible & rows.earnings].copy()
    for subset, flag in (("other", ~hits.preview), ("preview", hits.preview)):
        totals = (hits.aggregation_weight * flag).groupby([hits.forecast_date, hits.stock]).sum()
        matrix = totals.unstack().reindex(
            index=sorted(frame.forecast_date.unique()), columns=sorted(frame.stock.unique())
        ).fillna(0.0)
        sums = np.vstack([np.zeros(matrix.shape[1]), matrix.to_numpy().cumsum(axis=0)])
        date_id = matrix.index.get_indexer(frame.forecast_date)
        stock_id = matrix.columns.get_indexer(frame.stock)
        for lag in (13, 52):
            for offset in (0, PLACEBO_WEEKS):
                weeks = lag + offset
                left, right = lag_window(matrix.index, horizon, weeks)
                amount = sums[right[date_id], stock_id] - sums[left[date_id], stock_id]
                key = f"{subset}_{weeks}"
                frame[key] = np.log1p(amount)
                frame[key] -= frame.groupby(news.DAY)[key].transform("mean")
                # Daily rows are sorted by date, sector, then stock by news.features.
                frame[f"{key}_wrong"] = np.roll(frame[key].to_numpy().reshape(-1, 6), -1, axis=1).ravel()
    return frame


def stock_effects(daily: pd.DataFrame) -> list[str]:
    """Add a sum-to-zero stock intercept within each sector, omitting one redundant contrast."""
    columns = []
    for sector, group in daily.groupby("sector"):
        members = sorted(group.stock.unique())
        for stock in members[:-1]:
            key = f"stock_{stock}"
            daily[key] = daily.stock.eq(stock).astype(float) - daily.sector.eq(sector) / len(members)
            columns.append(key)
    return columns


def models(lags: tuple[int, ...], fixed: list[str]) -> dict[str, list[str]]:
    live = [f"{key}_{lag}" for lag in lags for key in ("other", "preview")]
    shifted = [f"{key}_{lag + PLACEBO_WEEKS}" for lag in lags for key in ("other", "preview")]
    combined = news.LEXICAL + live
    placebo = news.LEXICAL + shifted
    return {
        "calendar": live,
        "lexical": news.LEXICAL,
        "combined": combined,
        "placebo": placebo,
        "wrong": news.LEXICAL + [f"{key}_wrong" for key in live],
        "stock_only": fixed,
        "stock_calendar": fixed + live,
        "stock_lexical": fixed + news.LEXICAL,
        "stock_stale": fixed + news.ARMS["stale20"],
        "stock_wrong": fixed + news.ARMS["wrong_stock"],
        "stock_combined": fixed + combined,
        "stock_placebo": fixed + placebo,
    }


def main() -> None:
    panel, _ = common.load_panel(common.load_protocol(), "RRES-C6")
    rows, _ = news.read_corpus()
    daily = news.features(panel, rows)
    routes = common.load_json(news.REGISTRY)["quantitative_models"]
    results, forecasts = [], []
    for horizon in (1, 5):
        inputs = calendar_features(daily, rows, horizon)
        fixed = stock_effects(inputs)
        for lags, folds in [((13,), contract.LONG_TEST_FOLDS), ((13, 52), contract.LONG_TEST_FOLDS[1:])]:
            label = "quarter" if len(lags) == 1 else "quarter_year"
            # Ensure each arm has history for its complete window including the older placebo.
            start = inputs.forecast_date.min() + pd.Timedelta(weeks=max(lags) + PLACEBO_WEEKS) + WINDOW
            for route in routes:
                target = route["target"]
                if target.startswith("t1") != (horizon == 1):
                    continue
                frame = news.anchor_frame(route, inputs, panel, start)
                pred = news.predict(frame, target, arms=models(lags, fixed), folds=folds)
                forecasts.append(pred.assign(window=label))
                result = news.scores(pred, COMPARISONS)
                result.insert(0, "window", label)
                results.append(result)
                if len(lags) == 1:
                    later = pred.loc[pred.forecast_date.ge("2024-07-01")]
                    sensitivity = news.scores(later, COMPARISONS[-4:])
                    sensitivity.insert(0, "window", "quarter_later")
                    results.append(sensitivity)
                    if target == "t2_loo":
                        non_energy = pred.loc[pred.sector.ne("Energy")]
                        sensitivity = news.scores(non_energy, [
                            ("stock_only", "base"), ("stock_lexical", "base"),
                            ("stock_lexical", "stock_only"),
                        ], stocks_per_day=24)
                        sensitivity.insert(0, "window", "quarter_ex_energy")
                        results.append(sensitivity)
                print(result.iloc[:, [0, 1, 2, 3, 8, 9, 10, 11]].to_string(index=False), flush=True)
    common.atomic_text(RESULTS / "scores.csv", pd.concat(results).to_csv(
        index=False, float_format="%.8f", lineterminator="\n",
    ))
    common.atomic_parquet(LOCAL / "predictions.parquet", pd.concat(forecasts, ignore_index=True))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
