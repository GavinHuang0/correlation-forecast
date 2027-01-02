"""Check stored learning curves and refit a subset directly using scikit-learn."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.learning_grid import AGE, DATA, DEST, GRID, MODELS, ft


def direct(x, y, tr, va, te):
    def estimate(idx, a):
        model = make_pipeline(SimpleImputer(strategy="mean", keep_empty_features=True),
                              StandardScaler(), Ridge(alpha=len(idx)*a, solver="cholesky"))
        return model.fit(x[idx], y[idx])
    loss = [np.mean((estimate(tr, a).predict(x[va])-y[va])**2) for a in GRID]
    return estimate(np.concatenate((tr, va)), GRID[np.argmin(loss)]).predict(x[te])


def check_fold(panel, spec, masks):
    """First test half, draw 0 of widths 2 and 6, shortest and longest history."""
    fold = next(f for f in ft.CONF["folds"] if f["name"] == "fold_10")
    data, _, cols = ft.matrices(panel, spec)["brief"]
    x = data[cols].to_numpy(dtype=float)
    y = data[spec.response_column].to_numpy(dtype=float)
    industry = panel.sector.to_numpy()
    tr, va, te = (v.to_numpy() for v in ft.partitions(panel, spec, fold))
    draws = pd.read_csv(DEST/f"grid/{spec.name}_draws.csv")
    reported = draws[(draws.fold == fold["name"]) & (draws.draw == 0)].set_index(
        ["history", "width", "model"]).mse
    errors = []
    for age in ("1", "all"):
        idx = tr if age == "all" else tr[panel.forecast_date.iloc[tr].ge("2023-07-01")]
        for width in (2, 6):
            chosen = masks.loc[(width, 0)]
            include = panel.stock.isin(chosen.index[chosen == 1]).to_numpy()
            a, b, c = (v[include[v]] for v in (idx, va, te))
            pooled = direct(x, y, a, b, c)
            local = np.full(len(c), np.nan)
            for sector in np.unique(industry[c]):
                keep = industry == sector
                local[keep[c]] = direct(x, y, a[keep[a]], b[keep[b]], c[keep[c]])
            for m, pred in zip(MODELS, (pooled, .75*pooled+.25*local, local), strict=True):
                mse = np.mean((pred-y[c])**2)
                errors.append(abs(mse-reported.loc[(age, width, m)]))
    if not np.all(np.array(errors) < 1e-9):
        raise ValueError(f"Draw mismatch {spec.name} {errors}")
    return errors


def run():
    hashes = {}
    for file in ("native/audit.json", "grid/audit.json", "width/audit.json", "final_inputs.json"):
        audit = json.loads((DEST/file).read_text(encoding="utf-8"))
        for key, value in audit.get("files", audit).items():
            if hashes.setdefault(key, value) != value or ft.common.sha256_file(Path(key)) != value:
                raise ValueError(f"Changed input or forecast {key}")
    curves = pd.read_csv(DEST/"grid.csv").set_index(["target","scale","model","years","stocks","sample"])
    rows = curves.mse.unstack()
    w = rows.index.get_level_values("stocks")/6
    np.testing.assert_allclose(w*rows["in"] + (1-w)*rows["out"].fillna(0), rows.overall, atol=2e-10, rtol=0)
    if not (rows["out"].isna() == (w == 1)).all() or len(rows) != 600:
        raise ValueError("Incomplete cells")
    panel = ft.load()
    masks = pd.read_csv(DEST/"grid/assignments.csv").set_index(["width","draw"])
    errors, protected, total = [], 0, 0
    for spec in ft.core.target_specs():
        t = spec.name
        errors.extend(check_fold(panel, spec, masks))
        d = pd.read_parquet(DATA/f"final/{t}.parquet")
        current = [m+"_"+a for m in MODELS for a in AGE]
        if not d.loc[d.extended, current].eq(d.scorecard[d.extended], axis=0).all().all():
            raise ValueError("Changed protected forecasts")
        if d.duplicated(ft.INDEX).any() or not d.groupby("forecast_date").size().eq(30).all():
            raise ValueError("Unbalanced panel")
        if d.end_date.max() > pd.Timestamp("2026-06-30"):
            raise ValueError("Outside test period")
        protected += int(d.extended.sum())
        total += len(d)
    checks = dict(unique_files=len(hashes), refit_scores=len(errors), max_abs_mse_error=max(errors),
                  model_scale_cells=len(rows), stock_forecasts=total, protected=protected)
    ft.common.atomic_json(DEST/"verification.json", checks)
    print(checks)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
