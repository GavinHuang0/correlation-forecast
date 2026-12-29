"""Run the locked direct spread-return studies from the repository root."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts import spread_return_data as data
from scripts import spread_return_portfolio as portfolio
from scripts import stock_etf_spread_backtest as spread
from scripts.build_bollerslev_core_features import sha256_file


RESULTS = Path("experiments/spread_return/v1")


def feature_sets(cfg: dict, estimator: str) -> dict[str, list[str]]:
    f = cfg["features"]
    a = f["A_market"] + f["A_spread"]
    b = a + f["B_added"]
    if estimator == "xgboost":
        b = b + ["predicted_correlation"]
    c = b + data.NEWS + ["divergence_x_" + k for k in data.NEWS]
    return {"A": a, "B": b, "C": c}


def fold_parts(panel: pd.DataFrame, index: int) -> tuple[pd.DataFrame, ...]:
    test_id, valid_id = f"fold_{index:02d}", f"fold_{index - 1:02d}"
    train = panel[panel.fold.lt(valid_id)]
    valid = panel[panel.fold.eq(valid_id)]
    test = panel[panel.fold.eq(test_id)]
    if train.empty or valid.empty or test.empty:
        raise ValueError(f"Incomplete split for {test_id}")
    for left, right in [(train, valid), (valid, test)]:
        if left.end_date.max() >= right.forecast_date.min():
            raise ValueError(f"Overlapping target windows for {test_id}")
    return train, valid, test


def fit_predict(
    train: pd.DataFrame, valid: pd.DataFrame, test_x: pd.DataFrame,
    estimator: str, cfg: dict,
) -> tuple[np.ndarray, dict]:
    """No test labels enter this function, including during model selection."""
    keys = list(test_x)
    combined = pd.concat([train, valid], ignore_index=True)
    diagnostics = {}
    if estimator == "ridge":
        # sklearn uses summed error, so alpha = n * lambda for a mean loss.
        def fit(rows, penalty):
            model = make_pipeline(StandardScaler(), Ridge(alpha=len(rows) * penalty))
            return model.fit(rows[keys], rows.actual_return)

        scores = {}
        for penalty in cfg["ridge"]["lambdas"]:
            yhat = fit(train, penalty).predict(valid[keys])
            scores[penalty] = float(np.mean((valid.actual_return.to_numpy() - yhat) ** 2))
        chosen = min(scores, key=lambda val: (scores[val], -val))
        fitted = fit(combined, chosen)
        diagnostics = {
            "lambda": chosen, "validation_mse": scores,
            "intercept": float(fitted[-1].intercept_),
            "coefficients": fitted[-1].coef_.tolist(),
            "means": fitted[0].mean_.tolist(), "scales": fitted[0].scale_.tolist(),
        }
    elif estimator == "xgboost":
        fitted = xgb.XGBRegressor(**cfg["xgboost"])
        fitted.fit(combined[keys], combined.actual_return)
    else:
        raise ValueError(f"Unsupported estimator: {estimator}")
    return fitted.predict(test_x).astype(float), diagnostics


def walk_forward(panel: pd.DataFrame, study: dict, cfg: dict) -> tuple[pd.DataFrame, list]:
    eligible = panel[panel.forecast_date.ge(study["start"])]
    features = feature_sets(cfg, study["estimator"])
    rows, fits = [], []
    for index in range(study["first_test"], study["last_test"] + 1):
        train, valid, test = fold_parts(eligible, index)
        for model in study["models"]:
            keys = features[model]
            for part in (train, valid, test):
                if not np.isfinite(part[keys].to_numpy(float)).all():
                    raise ValueError(f"Missing predictor for {model} in split {index}")
            pred, diagnostic = fit_predict(
                train, valid, test[keys], study["estimator"], cfg
            )
            keep = ["fold", *data.KEYS, "rolling_beta", "end_date", "actual_return"]
            rows.append(test[keep].assign(model=model, predicted_return=pred))
            fits.append({
                "fold": f"fold_{index:02d}", "model": model, "features": keys,
                "train_rows": len(train), "validation_rows": len(valid),
                "test_rows": len(test), "train_label_end": str(train.end_date.max().date()),
                "validation_start": str(valid.forecast_date.min().date()),
                "validation_label_end": str(valid.end_date.max().date()),
                "test_start": str(test.forecast_date.min().date()), **diagnostic,
            })
    return pd.concat(rows, ignore_index=True), fits


def forecast_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    """Equal weight per observation for loss, per sector-date for ranking."""
    group_keys = ["model", "fold", "forecast_date", "sector"]
    ranks = pred.groupby(group_keys)[["predicted_return", "actual_return"]].rank()
    centered = ranks - ranks.groupby([pred[k] for k in group_keys]).transform("mean")
    x, y = centered.predicted_return, centered.actual_return
    sums = pd.DataFrame({"xy": x*y, "xx": x*x, "yy": y*y}).groupby(
        [pred[k] for k in group_keys]
    ).sum()
    ic = sums.xy / np.sqrt(sums.xx * sums.yy)
    metrics = []
    for model, scores in pred.groupby("model"):
        for fold, group in [("pooled", scores), *scores.groupby("fold")]:
            actual, forecast = group.actual_return, group.predicted_return
            err = actual - forecast
            mse = (err**2).mean()
            zero = (actual**2).mean()
            rank = ic.loc[model] if fold == "pooled" else ic.loc[(model, fold)]
            metrics.append({
                "fold": fold, "model": model, "rows": len(group),
                "dates": group.forecast_date.nunique(), "mse": mse,
                "rmse": np.sqrt(mse), "zero_rmse": np.sqrt(zero),
                "r2_vs_zero": 1 - mse / zero, "mae": err.abs().mean(),
                "sign_accuracy": (np.sign(forecast) == np.sign(actual)).mean(),
                "sector_rank_ic": rank.mean(), "rank_groups": rank.count(),
                "rank_groups_total": len(rank),
            })
    return pd.DataFrame(metrics)


def cost_ladder(daily: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    grid = pd.DataFrame({"cost_bps_per_side": params["cost_bps_per_side"]})
    results = daily.merge(grid, how="cross")
    results["transaction_cost"] = results.turnover * results.cost_bps_per_side / 10000
    results["net_return"] = results.gross_return - results.transaction_cost
    metrics = spread.performance_metrics(
        results.rename(columns={"model": "variant"}),
        annualization=params["annualization"], hac_lag=10,
    ).rename(columns={"variant": "model"})
    metrics["fold"] = metrics.fold.fillna("pooled")
    return results, metrics


def write_json(path: Path, value) -> None:
    path.write_bytes((json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def main() -> None:
    from scripts import spread_return_inference as inference

    cfg = data.load_config()
    assets, sessions, audit = data.load_assets(cfg)
    frame = data.build_panel(cfg, assets, sessions)
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(data.OUT / "panel.parquet", index=False)
    params = cfg["portfolio"]
    summary = {"protocol_sha256": sha256_file(data.PROTOCOL), "studies": {}}
    tables = []
    for name, study in cfg["studies"].items():
        directory = data.OUT / name
        directory.mkdir(exist_ok=True)
        pred, fits = walk_forward(frame, study, cfg)
        scores = forecast_metrics(pred)
        daily, positions = portfolio.backtest(pred, assets, sessions)
        returns, trading = cost_ladder(daily, params)
        net = returns[returns.cost_bps_per_side.eq(params["primary_cost_bps"])]
        paired = inference.compare(pred, net, cfg)
        for key, rows in [("predictions", pred), ("daily_returns", returns),
                          ("daily_positions", positions)]:
            rows.to_parquet(directory / f"{key}.parquet", index=False)
        write_json(directory / "fits.json", fits)
        pooled = scores[scores.fold.eq("pooled")]
        selected = trading[trading.fold.eq("pooled") &
                           trading.cost_bps_per_side.eq(params["primary_cost_bps"])]
        main_pairs = paired[paired.block_sessions.eq(cfg["inference"]["block_sessions"][0])]
        summary["studies"][name] = {
            "forecast": pooled.to_dict("records"),
            "portfolio": selected.to_dict("records"),
            "paired": main_pairs.to_dict("records"),
        }
        tables.append((scores.assign(study=name), trading.assign(study=name),
                       paired.assign(study=name)))
        print(name, pooled.to_string(index=False), main_pairs.to_string(index=False),
              sep="\n", flush=True)
    for label, frames in zip(["prediction_metrics", "portfolio_metrics", "comparisons"],
                             zip(*tables), strict=True):
        pd.concat(frames, ignore_index=True).to_csv(
            RESULTS / f"{label}.csv", index=False, float_format="%.12g", lineterminator="\n"
        )
    write_json(RESULTS / "summary.json", summary)
    files = [Path(__file__), Path(data.__file__), Path(portfolio.__file__),
             Path(inference.__file__), *data.OUT.rglob("*.parquet"),
             *data.OUT.glob("*/fits.json"), *RESULTS.glob("*.csv"), RESULTS / "summary.json"]
    write_json(RESULTS / "manifest.json", {
        "protocol_sha256": summary["protocol_sha256"], "prices": audit,
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "sklearn": sklearn.__version__,
                     "xgboost": xgb.__version__},
        "sha256": {p.resolve().relative_to(Path.cwd()).as_posix(): sha256_file(p)
                   for p in sorted(files)},
    })


if __name__ == "__main__":
    main()
