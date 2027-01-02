"""Matched post-release Qwen vs FLAN forecast trial. See forecast_review/qwen/DESIGN.md."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from scripts import forecast_news_audit as news
from scripts import forecast_quant_audit as quant
from scripts.forecast_qwen_benchmark import REPORT, read_flan, read_qwen, indexed, digest
from scripts.forecast_qwen_extract import CORPUS, GROUPS, OUT, ROOT, rows
from scripts.semantic_news_v4.build_soft_route_features import COUPLING6, DEFAULT_OUTPUT_ROOT

START, TEST, END = "2025-10-01", "2026-01-01", "2026-06-30"
KEYS = news.KEYS
MODELS = ("qwen", "flan")
CURRENT = list(COUPLING6[::2])
DAILY = DEFAULT_OUTPUT_ROOT / "daily_soft_route.parquet"
ARMS = {
    "mention": ["visible"],
    "lexical": news.LEXICAL,
    **{m: [f"{m}_{i}" for i in range(4)] for m in (*MODELS, "wrong_stock")},
    **{m + "_sector": [f"{m}_sector_{i}" for i in range(3)] for m in MODELS},
}


def diagnostics(scores):
    p = np.array(list(scores.values()))
    avg = p.mean(axis=1)
    return {
        "n": len(p),
        "order_agreement": float((p[:, 0].argmax(1) == p[:, 1].argmax(1)).mean()),
        "mean_relative_weights": avg.mean(axis=0).tolist(),
        "top_choice_counts": np.bincount(avg.argmax(1), minlength=4).tolist(),
        "mean_normalized_entropy": float(-(avg * np.log(avg.clip(1e-30))).sum(axis=1).mean() / np.log(4)),
    }


def features(scope, selected, scores):
    """Separate the target mention and sector representations. Zero-fill absent articles."""
    scope = scope.sort_values(KEYS).reset_index(drop=True)
    if scope.duplicated(KEYS).any() or not scope.groupby(news.DAY).stock.nunique().eq(6).all():
        raise ValueError("Expected six distinct stocks in every sector-date")
    weights = selected.aggregation_weight
    if not selected.role.isin(["I", "P", "C"]).all() or not weights.gt(0).all():
        raise ValueError("Invalid role or aggregation weight")
    values = selected[KEYS].copy()
    values["denom"] = weights
    for col in news.LEXICAL:
        values[col] = weights * (selected.visible & selected[col])
    for name in MODELS:
        prob = pd.DataFrame({key: pair.mean(axis=0) for key, pair in scores[name].items()}).T
        if set(selected.article_id) != set(prob.index) or not np.allclose(prob.sum(axis=1), 1):
            raise ValueError("Incomplete article scores")
        weighted = prob.loc[selected.article_id].to_numpy() * weights.to_numpy()[:, None]
        values[ARMS[name]] = weighted * selected.visible.to_numpy()[:, None]
        signs = np.where(selected.role.eq("C"), 1, -1)
        values[ARMS[name + "_sector"]] = weighted[:, :3] * signs[:, None]
    sums = values.groupby(KEYS).sum()
    frame = scope.merge(sums, on=KEYS, how="left", validate="one_to_one")
    if frame.denom.notna().sum() != len(sums):
        raise ValueError("Assignments outside daily panel")
    frame[sums.columns] = frame[sums.columns].fillna(0.)
    for name in MODELS:
        columns = ARMS[name + "_sector"]
        frame[columns] = frame[columns].div(frame.denom.where(frame.denom.gt(0), 1.), axis=0)
    if not np.allclose(frame[ARMS["flan_sector"]], frame[CURRENT], atol=1e-12, rtol=0):
        raise ValueError("Failed to reproduce archived FLAN contrasts")
    cols = news.LEXICAL + ARMS["qwen"] + ARMS["flan"]
    frame[cols] = np.log1p(frame[cols])
    frame[cols] = news.center(frame, cols)
    q = frame[ARMS["qwen"]].to_numpy().reshape(-1, 6, 4)
    frame[ARMS["wrong_stock"]] = np.roll(q, -1, axis=1).reshape(-1, 4)
    return frame


def monthly_forecasts(panel, arms=ARMS):
    """The training mask uses actual end sessions, not a row-count approximation."""
    results = []
    if panel.end_date.isna().any() or not panel.end_date.between(panel.forecast_date, END).all():
        raise ValueError("Missing or invalid target end")
    for month, test in panel[panel.forecast_date.ge(TEST)].groupby(pd.Grouper(key="forecast_date", freq="MS")):
        train = panel.loc[panel.end_date.lt(month)]
        if train.empty or test.empty or train.end_date.max() >= test.forecast_date.min():
            raise ValueError("Invalid or empty chronological split")
        residual = train.actual_fisher_z - train.predicted_fisher_z
        pred = test[KEYS + ["fold", "target", "actual_fisher_z", "actual_correlation", "end_date"]].copy()
        pred["train_rows"] = len(train)
        pred["train_last_target_end"] = train.end_date.max()
        pred["base"] = test.predicted_fisher_z
        for name, cols in arms.items():
            scale = StandardScaler().fit(train[cols])
            fit = Ridge(alpha=.1 * len(train), fit_intercept=False)
            fit.fit(scale.transform(train[cols]), residual)
            pred[name] = pred.base + fit.predict(scale.transform(test[cols]))
        results.append(pred)
    return pd.concat(results, ignore_index=True)


def compare(pred):
    """The same 10-day moving blocks, spanning month changes within the H1 test."""
    loss = pred[["base", *ARMS]].sub(pred.actual_fisher_z, axis=0).pow(2)
    if not np.isfinite(loss.to_numpy()).all() or not pred.groupby("forecast_date").size().eq(30).all():
        raise ValueError("Missing scores or stocks")
    daily = loss.groupby([pred.fold, pred.forecast_date]).sum()
    months = loss.groupby(pred.forecast_date.dt.month).sum()
    samples = pd.DataFrame(quant.block_totals(daily), columns=daily.columns)
    pairs = [(n, "base") for n in ARMS]
    pairs += [("qwen", n) for n in ("flan", "mention", "lexical", "wrong_stock")]
    pairs.append(("qwen_sector", "flan_sector"))
    for name, ref in pairs:
        lo, hi = np.quantile(100 * (1 - samples[name] / samples[ref]), [.025, .975])
        gains = 100 * (1 - months[name] / months[ref])
        yield dict(
            target=pred.target.iloc[0], model=name, reference=ref, n=len(loss), dates=len(daily),
            z_rmse=np.sqrt(loss[name].mean()), base_z_rmse=np.sqrt(loss[ref].mean()),
            rho_rmse=np.sqrt(np.square(np.tanh(pred[name]) - pred.actual_correlation).mean()),
            gain_pct=100 * (1 - loss[name].sum() / loss[ref].sum()), lower95=lo, upper95=hi,
            months_won=int((gains > 0).sum()), **{f"month_{m}": g for m, g in gains.items()},
        )


def main():
    articles = indexed(rows("forecast"))
    scores = {"flan": read_flan(articles), "qwen": read_qwen("forecast", articles)["group"]}
    assignments, _ = news.read_corpus()
    selected = assignments.loc[assignments.selected & assignments.forecast_date.between(START, END)]
    scope = pd.read_parquet(DAILY, columns=KEYS + CURRENT)
    scope["forecast_date"] = pd.to_datetime(scope.forecast_date)
    daily = features(scope[scope.forecast_date.between(START, END)], selected, scores)
    ends = pd.read_parquet(quant.PANEL, columns=KEYS + ["target_etf_t2_end_date", "target_loo_t2_end_date"])
    daily = daily.merge(ends, how="left", on=KEYS, validate="one_to_one")
    registry = json.loads(quant.REGISTRY.read_text("utf8"))
    inputs = {quant.PANEL, quant.REGISTRY, DAILY, ROOT / news.SOURCE, ROOT / news.ARTICLES,
              CORPUS / "predictions.jsonl", CORPUS / "selected_assignments.parquet",
              CORPUS / "selected_articles.jsonl.gz", OUT / "forecast_qwen.jsonl"}
    forecasts, summaries = [], []
    for route in registry["quantitative_models"]:
        path = ROOT / route["prediction_artifact"]
        inputs.add(path)
        target = route["target"]
        quant_oos = pd.read_parquet(path, filters=[("target", "=", target), ("model", "=", route["model"])])
        panel = quant_oos[quant_oos.forecast_date.between(START, END)].merge(
            daily, on=KEYS, how="left", validate="one_to_one"
        )
        panel["end_date"] = (panel[f"target_{target[-3:]}_t2_end_date"] if target.startswith("t2")
                             else panel.forecast_date)
        pred = monthly_forecasts(panel)
        if len(pred) != (119 if target.startswith("t2") else 123) * 30:
            raise ValueError("Unexpected test dates")
        forecasts.append(pred)
        summaries.extend(compare(pred))
    details = {
        "labels": list(GROUPS), "selected_assignments": len(selected), "dates": daily.forecast_date.nunique(),
        "direct_visible_assignments": int(selected.visible.sum()),
        "direct_visible_articles": int(selected.loc[selected.visible, "article_id"].nunique()),
        "article_scores": {model: diagnostics(s) for model, s in scores.items()},
        "sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(inputs)},
    }
    frame = pd.DataFrame(summaries)
    frame.to_csv(REPORT / "pilot.csv", index=False, float_format="%.9f")
    (REPORT / "pilot.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf8")
    pd.concat(forecasts, ignore_index=True).to_parquet(OUT / "pilot_predictions.parquet", index=False)
    print(frame.loc[frame.target.eq("t2_etf")].iloc[:, :12].to_string(index=False))


if __name__ == "__main__":
    main()
