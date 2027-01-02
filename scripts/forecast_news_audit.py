"""Audit news coverage and test stock-specific corrections on saved OOS forecasts."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.quant_deterministic_news_training_v4 import common, contract, run_final_comparison

ROOT = Path("data/features/news_semantic")
SOURCE = ROOT / "massive_v2/article_target_assignments.parquet"
SELECTED = ROOT / "massive_v3/flan_w17_lite_k16/selected_assignments.parquet"
ARTICLES = SOURCE.parent / "semantic_articles.parquet"
REGISTRY = Path("models/active/registry.json")
RESULTS = Path("experiments/forecast_review/news")
LOCAL = Path("outputs/forecast_review/news")
DAY = ["forecast_date", "sector"]
KEYS = [*DAY, "stock"]
EVENT = re.compile(r"\b(?:earnings|eps|quarterly results|q[1-4] results)\b", re.I)
PREVIEW = re.compile(
    r"\b(?:preview|ahead of|set to report|will report|expected to|to report|"
    r"what to expect|upcoming|before earnings|reports? tomorrow)\b", re.I
)
LEXICAL = ["visible", "earnings", "preview"]
ARMS = {
    "flan_target": list(contract.CURRENT_9[:3]),
    "direct": ["direct"],
    "visible": ["visible"],
    "earnings_only": ["visible", "earnings"],
    "lexical": LEXICAL,
    "wrong_stock": [f"{key}_wrong" for key in LEXICAL],
    "stale20": [f"{key}_lag" for key in LEXICAL],
    "uncapped": [f"{key}_all" for key in LEXICAL],
    "buffer30": [f"{key}_buffer" for key in LEXICAL],
}


def read_corpus() -> tuple[pd.DataFrame, pd.DataFrame]:
    # Two different nested fields named "direct". Name them before pandas conversion.
    fields = [
        "assignment_id", "article_id", *DAY, "target_ticker", "role",
        "aggregation_weight", "source_query_scope_complete", "candidate_assignment_complete",
        "point_in_time_version_safe", "entity_map_effective_dated", "duplication_group_size",
        "candidate_roles.direct", "roles.direct",
    ]
    raw = pq.read_table(SOURCE, columns=fields)
    lookup = {"candidate_roles.direct": "direct", "roles.direct": "visible", "target_ticker": "stock"}
    assignments = raw.rename_columns([lookup.get(key, key) for key in fields]).to_pandas()
    selected = pd.read_parquet(SELECTED, columns=["assignment_id", "article_id", "text_sha256"])
    articles = pd.read_parquet(ARTICLES, columns=[
        "provider_article_id", "model_text", "model_text_sha256", "forecast_date", "published_at_utc",
        "cutoff_utc", "source_description_char_count", "description_was_bounded", "headline_sha256",
    ]).rename(columns={"provider_article_id": "article_id", "model_text_sha256": "text_sha256"})
    for frame in (assignments, articles):
        frame["forecast_date"] = pd.to_datetime(frame.forecast_date)
        if not frame.forecast_date.between("2022-11-01", "2026-06-30").all():
            raise ValueError("Unexpected dates outside the research archive")
    pub = pd.to_datetime(articles.published_at_utc, utc=True)
    cutoff = pd.to_datetime(articles.cutoff_utc, utc=True)
    local = cutoff.dt.tz_convert("America/New_York").dt.tz_localize(None)
    if not (pub.lt(cutoff) & local.eq(articles.forecast_date + pd.Timedelta(hours=9))).all():
        raise ValueError("Expected publication strictly before 09:00 ET on forecast date")
    articles["age_hours"] = (cutoff - pub).dt.total_seconds() / 3600
    articles["selected"] = articles.article_id.isin(selected.article_id)
    articles["earnings"] = articles.model_text.str.contains(EVENT)
    articles["preview"] = articles.earnings & articles.model_text.str.contains(PREVIEW)
    if not assignments[["source_query_scope_complete", "candidate_assignment_complete"]].all().all():
        raise ValueError("Incomplete news scope")
    assignments = assignments.merge(
        articles[["forecast_date", "article_id", "text_sha256", "age_hours", "earnings", "preview"]],
        how="left", on=["forecast_date", "article_id"], validate="many_to_one",
    )
    if assignments.age_hours.isna().any() or not np.allclose(
        assignments.aggregation_weight, np.exp2(-assignments.age_hours / 12)
    ):
        raise ValueError("Inconsistent article assignment date or recency weight")
    assignments = assignments.merge(
        selected, on=["assignment_id", "article_id", "text_sha256"], how="left",
        validate="one_to_one", indicator=True,
    )
    assignments["selected"] = assignments.pop("_merge").eq("both")
    if assignments.selected.sum() != len(selected) or (assignments.visible & ~assignments.direct).any():
        raise ValueError("Selection or text mismatch")
    return assignments, articles


def audit(panel: pd.DataFrame, rows: pd.DataFrame, articles: pd.DataFrame) -> dict:
    selected = rows[rows.selected]
    texts = articles[articles.selected]
    stock_sets = selected.groupby([*DAY, "article_id"]).stock.nunique()
    sector = panel.groupby(DAY)[list(contract.COUPLING_6)]
    spread = sector.max() - sector.min()
    idio = selected.role.eq("I")
    return {
        "source_articles": len(articles), "selected_articles": len(texts),
        "selected_assignments": len(selected), "sector_article_dates": len(stock_sets),
        "sector_article_dates_all_six_assigned": int(stock_sets.eq(6).sum()),
        "sector_dates": len(spread),
        "sector_dates_with_all_c6": int(spread.notna().all(axis=1).sum()),
        "sector_dates_any_c6_varies_1e_12": int(spread.gt(1e-12).any(axis=1).sum()),
        "max_abs_within_sector_c6_range": float(spread.max().max()),
        "stock_dates": len(panel),
        "stock_dates_with_I": len(selected.loc[idio, KEYS].drop_duplicates()),
        "stock_dates_with_visible": len(selected.loc[selected.visible, KEYS].drop_duplicates()),
        "stock_dates_with_visible_earnings": len(
            selected.loc[selected.visible & selected.earnings, KEYS].drop_duplicates()
        ),
        "I": int(idio.sum()), "I_NVDA": int((idio & selected.stock.eq("NVDA")).sum()),
        "I_without_visible_direct": int((idio & ~selected.visible).sum()),
        "direct": int(selected.direct.sum()),
        "direct_routed_common": int((selected.direct & selected.role.eq("C")).sum()),
        "visible_direct": int(selected.visible.sum()),
        "selected_article_age_below_30_min": int(texts.age_hours.lt(0.5).sum()),
        "selected_bounded_description": int(texts.description_was_bounded.sum()),
        "selected_articles_duplicate_headline_same_date": int(
            texts.duplicated(["forecast_date", "headline_sha256"]).sum()
        ),
        "selected_articles_duplicate_text_same_date": int(
            texts.duplicated(["forecast_date", "text_sha256"]).sum()
        ),
        "selected_articles_duplicate_text_all_dates": int(texts.duplicated("text_sha256").sum()),
        "max_duplication_group_size": int(selected.duplication_group_size.max()),
        "selected_version_safe_rows": int(selected.point_in_time_version_safe.sum()),
        "selected_effective_dated_rows": int(selected.entity_map_effective_dated.sum()),
    }


def coverage(panel: pd.DataFrame, rows: pd.DataFrame, articles: pd.DataFrame) -> pd.DataFrame:
    def half(frame):
        dates = frame.forecast_date.dt
        return dates.year.astype(str) + np.where(dates.month.le(6), "H1", "H2")

    dates = panel.groupby(half(panel)).forecast_date.nunique()
    selected = articles[articles.selected]
    result = pd.DataFrame({"dates": dates, "articles": articles.groupby(half(articles)).size()})
    result["selected"] = selected.groupby(half(selected)).size()
    result["selected_per_date"] = result.selected / dates
    result["median_description_chars"] = selected.groupby(half(selected)).source_description_char_count.median()
    for key, mask in {"I": rows.role.eq("I"), "visible": rows.visible}.items():
        hits = rows[rows.selected & mask].drop_duplicates(KEYS)
        result[f"{key}_stock_date_fraction"] = hits.groupby(half(hits)).size() / panel.groupby(half(panel)).size()
    return result.rename_axis("period").reset_index()


def center(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return frame[columns] - frame.groupby(DAY)[columns].transform("mean")


def features(panel: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    # A direct article can also have been classified as common in the original I/P/C split.
    hits = rows.loc[rows.direct].copy()
    hits["earnings"] &= hits.visible
    hits["preview"] &= hits.visible
    weighted = {}
    for suffix, keep in [
        ("", hits.selected), ("_all", hits.direct), ("_buffer", hits.age_hours.ge(0.5)),
    ]:
        for key in (["direct", *LEXICAL] if not suffix else LEXICAL):
            weighted[key + suffix] = hits.aggregation_weight * (keep & hits[key])
    totals = hits[KEYS].assign(**weighted).groupby(KEYS).sum()
    fields = list(contract.CURRENT_9[:3])
    daily = panel[[*contract.PANEL_KEYS, *fields]].merge(
        np.log1p(totals), on=KEYS, how="left", validate="one_to_one"
    ).sort_values(KEYS).reset_index(drop=True)
    if not daily.groupby(DAY).stock.nunique().eq(6).all():
        raise ValueError("Sector centering requires the full six-stock panel")
    daily[list(weighted)] = daily[list(weighted)].fillna(0.0)
    cols = [*fields, *weighted]
    daily[cols] = center(daily, cols)
    daily[[f"{key}_lag" for key in LEXICAL]] = daily.groupby("stock")[LEXICAL].shift(20)
    # Each sorted sector-day has exactly six rows. Rotate within, never across, a date.
    values = daily[LEXICAL].to_numpy().reshape(-1, 6, len(LEXICAL))
    daily[[f"{key}_wrong" for key in LEXICAL]] = np.roll(values, -1, axis=1).reshape(len(daily), -1)
    return daily


def anchor_frame(route: dict, daily: pd.DataFrame, panel: pd.DataFrame, first: pd.Timestamp) -> pd.DataFrame:
    target = route["target"]
    base = pd.read_parquet(route["prediction_artifact"], filters=[
        ("target", "=", target), ("model", "=", route["model"])
    ])
    base["forecast_date"] = pd.to_datetime(base.forecast_date)
    base = base[base.forecast_date.between(first, "2026-06-30")]
    frame = base.merge(daily, on=list(contract.PANEL_KEYS), how="left", validate="one_to_one")
    frame["end_date"] = frame.forecast_date
    if target.startswith("t2"):
        end = f"target_{target[-3:]}_t2_end_date"
        frame["end_date"] = panel.set_index(KEYS)[end].reindex(frame.set_index(KEYS).index).to_numpy()
    if frame.end_date.isna().any() or frame.end_date.max() > pd.Timestamp("2026-06-30"):
        raise ValueError("Invalid target end dates")
    return frame


def predict(
    frame: pd.DataFrame,
    target: str,
    *,
    arms: dict[str, list[str]] = ARMS,
    folds: tuple[str, ...] = contract.LONG_TEST_FOLDS,
) -> pd.DataFrame:
    """Fixed no-intercept OLS on earlier out-of-sample errors only."""
    fields = [*contract.PREDICTION_KEYS, "actual_fisher_z", "actual_correlation"]
    conflicts = set(arms).intersection([*fields, "base", "window"])
    if conflicts:
        raise ValueError(f"Reserved forecast columns in model names: {sorted(conflicts)}")
    predictions = []
    for fold in folds:
        train, validation, test, _ = common.long_split(frame, target, fold)
        history = pd.concat([train, validation])
        if history.end_date.isna().any() or history.end_date.max() >= test.forecast_date.min():
            raise ValueError("Unmatured outcome in correction history")
        residual = history.actual_fisher_z - history.predicted_fisher_z
        result = test[fields].copy()
        result["base"] = test.predicted_fisher_z
        for name, cols in arms.items():
            beta, _, rank, _ = np.linalg.lstsq(history[cols], residual, rcond=None)
            if rank != len(cols):
                raise ValueError(f"Rank-deficient fit for {target} {fold} {name}")
            result[name] = result.base + test[cols].to_numpy() @ beta
        if not np.isfinite(result[list(arms)]).all().all():
            raise ValueError("Non-finite test prediction")
        predictions.append(result)
    return pd.concat(predictions, ignore_index=True)


def scores(
    pred: pd.DataFrame, comparisons: list[tuple[str, str]], *, stocks_per_day: int = 30
) -> pd.DataFrame:
    fields = sorted({name for pair in comparisons for name in pair})
    losses = pred[fields].sub(pred.actual_fisher_z, axis=0).pow(2)
    daily = losses.groupby([pred.fold, pred.forecast_date]).sum()
    counts = pred.groupby(["fold", "forecast_date"]).size()
    if not counts.eq(stocks_per_day).all() or pred.stock.nunique() != stocks_per_day or pred.duplicated(KEYS).any():
        raise ValueError("Incomplete evaluation date")
    folds = daily.groupby("fold").sum()
    rows = []
    for name, reference in comparisons:
        paired = daily[[name, reference]].rename(columns={name: "candidate_sse", reference: "base_sse"})
        paired["rows"] = counts
        result = run_final_comparison.paired_bootstrap(paired.reset_index())
        low, high = result["incremental_mse_r2_bootstrap_95pct"]
        gains = 100 * (1 - folds[name] / folds[reference])
        rows.append({
            "target": pred.target.iloc[0], "correction": name, "reference": reference,
            "rows": len(pred), "dates": len(daily),
            "z_rmse": np.sqrt(losses[name].mean()),
            "rho_rmse": np.sqrt((np.tanh(pred[name]) - pred.actual_correlation).pow(2).mean()),
            "mse_gain_pct": 100 * result["incremental_mse_r2"], "lo_pct": 100 * low,
            "hi_pct": 100 * high, "folds_won": int(gains.gt(0).sum()), **gains.to_dict(),
        })
    return pd.DataFrame(rows)


def add_overlay(pred: pd.DataFrame, frame: pd.DataFrame, c6_path: Path) -> pd.DataFrame:
    """Apply the within-sector increment on top of the saved XGB-based C6 overlay."""
    keys = list(contract.PREDICTION_KEYS)
    xgb = pd.read_parquet(contract.QUANT_V2_PREDICTIONS_PATH, filters=[
        ("target", "=", "t2_etf"), ("model", "=", "xgboost")
    ])
    overlay = pd.read_parquet(c6_path, filters=[("target", "=", "t2_etf")])
    for table in (xgb, overlay):
        table["forecast_date"] = pd.to_datetime(table.forecast_date)
    # Sector-constant C6 is orthogonal to each centered regressor. Training on the
    # XGB residuals therefore needs no backfill of unavailable C6 history.
    index = [*keys, "actual_fisher_z"]
    replaced = frame.drop(columns="predicted_fisher_z").merge(
        xgb[[*index, "predicted_fisher_z"]], on=index, how="left", validate="one_to_one"
    )
    xgb_pred = predict(replaced, "t2_etf")
    result = pred.merge(
        overlay[[*index, "predicted_fisher_z"]].rename(columns={"predicted_fisher_z": "c6"}),
        on=index, how="left", validate="one_to_one",
    )
    increment = xgb_pred[index].assign(delta=xgb_pred.lexical - xgb_pred.base, xgb=xgb_pred.base)
    result = result.merge(increment, on=index, how="left", validate="one_to_one")
    if result[["c6", "delta", "xgb"]].isna().any().any():
        raise ValueError("Unmatched overlay forecasts")
    spread = (result.c6 - result.xgb).groupby([result.forecast_date, result.sector])
    if (spread.max() - spread.min()).max() > 1e-12:
        raise ValueError("C6 increment is not constant within sector")
    result["c6_plus_lexical"] = result.c6 + result.pop("delta")
    return result.drop(columns="xgb")


def main() -> None:
    panel, _ = common.load_panel(common.load_protocol(), "RRES-C6")
    rows, articles = read_corpus()
    details = audit(panel, rows, articles)
    counts = coverage(panel, rows, articles)
    daily = features(panel, rows)
    registry = common.load_json(REGISTRY)
    sources = {SOURCE, SELECTED, ARTICLES, REGISTRY, contract.PANEL_PATH}
    forecasts = []
    results = []
    for route in registry["quantitative_models"]:
        target = route["target"]
        sources.add(Path(route["prediction_artifact"]))
        # Drop the first 20 dates from every fit for a common stale-control warm-up.
        frame = anchor_frame(route, daily, panel, daily.forecast_date.unique()[20])
        pred = predict(frame, target)
        comparisons = [(key, "base") for key in ARMS] + [
            ("lexical", key) for key in ("visible", "earnings_only", "flan_target", "wrong_stock", "stale20")
        ]
        if target == "t2_etf":
            overlay = next(row for row in registry["semantic_overlays"] if row["id"] == "rres_c6_t2_etf")
            c6_path = Path(overlay["prediction_artifact"])
            sources.add(c6_path)
            pred = add_overlay(pred, frame, c6_path)
            comparisons.extend([("c6_plus_lexical", "c6"), ("c6_plus_lexical", "base")])
        forecasts.append(pred)
        result = scores(pred, comparisons)
        print(result.iloc[:len(ARMS), :11].to_string(index=False), flush=True)
        results.append(result)
        later = pred.loc[pred.forecast_date.ge("2024-07-01")]
        checks = scores(later, [("lexical", "base")]).iloc[0]
        delta = (pred.actual_fisher_z - pred.base).pow(2) - (pred.actual_fisher_z - pred.lexical).pow(2)
        details.setdefault("lexical_sensitivity", {})[target] = {
            "after_2024H1_gain_pct": float(checks.mse_gain_pct),
            "after_2024H1_interval_pct": [float(checks.lo_pct), float(checks.hi_pct)],
            "sse_reduction_by_sector": delta.groupby(pred.sector).sum().to_dict(),
        }
    details["input_sha256"] = {path.as_posix(): common.sha256_file(path) for path in sorted(sources)}
    common.atomic_json(RESULTS / "audit.json", details)
    common.atomic_text(RESULTS / "coverage.csv", counts.to_csv(index=False, float_format="%.6f", lineterminator="\n"))
    common.atomic_text(RESULTS / "scores.csv", pd.concat(results).to_csv(
        index=False, float_format="%.8f", lineterminator="\n",
    ))
    common.atomic_parquet(LOCAL / "predictions.parquet", pd.concat(forecasts, ignore_index=True))


if __name__ == "__main__":
    main()
