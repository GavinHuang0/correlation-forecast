"""Descriptive residual dependence on forecast dates. No features or model fits."""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import protected_calibration as study
from scripts.forecast_evidence import weights
from scripts.forecast_transfer import common, csv

ROOT = study.RESULTS.parent / "residuals/common"
COMPONENTS = ("cross_sector", "extra_sector", "stock_remainder")


def components(errors):
    """Daily loss and distinct-pair cross-products in a balanced sector panel."""
    e = np.asarray(errors, dtype=float)
    if e.ndim != 3 or min(e.shape[1:]) < 2 or not np.isfinite(e).all():
        raise ValueError("Need complete dates by sectors by companies")
    _, g, n = e.shape
    sector, market = e.mean(axis=2), e.mean(axis=(1, 2))
    loss = (e * e).mean(axis=(1, 2))
    avg_sector_square = (sector**2).mean(axis=1)
    # Remove the product of each stock with itself from same-sector pair products,
    # then remove every same-sector pair from the cross-sector products.
    within = (n * avg_sector_square - loss) / (n - 1)
    across = (g * market**2 - avg_sector_square) / (g - 1)
    parts = np.column_stack((across, within - across, loss - within))
    projections = {"market": market[:, None], "sector_minus_market": sector-market[:, None],
                   "stock_minus_sector": (e-sector[:, :, None]).reshape(len(e), -1)}
    np.testing.assert_allclose(parts.sum(axis=1), loss, atol=1e-13)
    np.testing.assert_allclose(sum((x*x).mean(axis=1) for x in projections.values()), loss, atol=1e-13)
    return loss, parts, projections


def cross_half_bias(errors, folds):
    """Contrast same-sample bias squares and products across distinct half-years."""
    e = errors.reshape(len(errors), -1)
    half = np.stack([e[folds == f].mean(axis=0) for f in np.unique(folds)])
    if len(half) < 2:
        raise ValueError("Need at least two half-years")
    off = (half.sum(axis=0)**2 - np.sum(half**2, axis=0))/(len(half)*(len(half)-1))
    return np.mean(e.mean(axis=0)**2), np.mean(off)


def lag_pairs(pos, folds, lag):
    """Use exact exchange lags within the same fitted half-year, even after omissions."""
    if lag < 1 or (np.diff(pos) <= 0).any():
        raise ValueError("Expected chronological forecast dates and positive lag")
    prior = np.searchsorted(pos, pos-lag)
    current = np.flatnonzero((pos[prior] == pos-lag) & (folds[prior] == folds))
    return current, prior[current]


def correlation(moments):
    """Pooled Pearson correlations from joint first and second moments."""
    x, y, xx, yy, xy = np.moveaxis(np.asarray(moments), -1, 0)
    return (xy-x*y)/np.sqrt((xx-x*x)*(yy-y*y))


def persistence(target, d, projections, horizon, draws):
    rows = []
    folds = d.fold.to_numpy()
    for lag in sorted({1, horizon, 5, 10, 21}):
        i, j = lag_pairs(d.position.to_numpy(), folds, lag)
        mature = d.end_date.to_numpy()[j] < d.forecast_date.to_numpy()[i]
        if not np.all(mature == (lag >= horizon)):
            raise ValueError("Maturity disagrees with exchange calendar")
        for name, x in projections.items():
            a, b = x[i], x[j]
            daily = np.stack([arr.mean(axis=1) for arr in (a, b, a*a, b*b, a*b)], axis=1)
            for sample, keep in [("all", np.ones(len(i), bool)), ("omit_2025h1", folds[i] != "fold_11")]:
                w = draws[:, i[keep]]
                boot = correlation((w @ daily[keep])/w.sum(axis=1, keepdims=True))
                lo, hi = np.quantile(boot, [.025, .975])
                rows.append(dict(target=target, sample=sample, lag=lag, component=name,
                                 mature=bool(mature.all()), dates=int(keep.sum()),
                                 r=correlation(daily[keep].mean(axis=0)), lo=lo, hi=hi))
    return rows


def analyze(target, states):
    path = study.OUTPUT / f"{target}.parquet"
    audit = common.load_json(study.RESULTS / "audit.json")
    if common.sha256_file(path) != audit["output_sha256"][path.as_posix()]:
        raise ValueError("New forecast archive")
    horizon = study.cal.HORIZONS[target]
    model = "extended_" + study.primary(target) if target.endswith("etf") else study.BASE
    p = pd.read_parquet(path).sort_values(["forecast_date","sector","stock"])
    ids = p[["sector","stock"]].drop_duplicates()
    if (len(ids) != 30 or ids.stock.nunique() != 30 or not ids.groupby("sector").size().eq(6).all()
            or p.duplicated(["forecast_date","stock"]).any() or not p.target.eq(target).all()
            or not p.groupby("forecast_date").size().eq(30).all()):
        raise ValueError("Unbalanced stock universe")
    d = p[["target", "fold", "forecast_date", "end_date", "stress"]].drop_duplicates().reset_index(drop=True)
    if len(p) != len(d)*30 or tuple(d.fold.unique()) != study.cal.TEST:
        raise ValueError("Ambiguous date metadata")
    d[["position","vix"]] = states.loc[d.forecast_date, ["position","vix"]].reset_index(drop=True)
    if not d.stress.equals(d.vix.ge(25)):
        raise ValueError("Lagged VIX discrepancy")
    e = (p[model]-p.actual_fisher_z).to_numpy().reshape(len(d), 5, 6)
    loss, parts, proj = components(e)
    d["mean_prediction"] = p[model].to_numpy().reshape(-1, 30).mean(axis=1)
    d["mean_actual"] = p.actual_fisher_z.to_numpy().reshape(-1, 30).mean(axis=1)
    d["bias"] = e.mean(axis=(1,2))
    d["overpredicted"] = (e > 0).sum(axis=(1,2))
    rho = (np.tanh(p[model])-p.actual_correlation).to_numpy().reshape(len(d), 30)
    d["rho_mse"] = (rho**2).mean(axis=1)
    d["rho_bias"] = rho.mean(axis=1)
    d["rho_loss_pct"] = 100*d.rho_mse/d.rho_mse.sum()
    d["mse"] = loss
    d["loss_pct"] = 100*loss/loss.sum()
    d["rank"] = d.mse.rank(ascending=False, method="first").astype(int)
    d[list(COMPONENTS)] = parts
    sizes = tuple(d.groupby("fold").size())
    draws = weights(sizes, 20)
    rows = []
    # The worst single-day shock was identified retrospectively.
    shock = pd.Timestamp("2025-04-07")
    hit = d.forecast_date.le(shock) & d.end_date.ge(shock)
    all_days = np.ones(len(d), bool)
    masks = {"all": all_days, "omit_2025h1": d.fold.ne("fold_11"), "contains_0407": hit,
             "omit_0407": ~hit, "apr_may_2025": d.forecast_date.between("2025-04-01","2025-05-31"),
             "worst_5pct": d["rank"].le(round(.05*len(d))), "worst_10": d["rank"].le(10),
             "prior_vix_lt15": d.vix.lt(15), "prior_vix_15_25": d.vix.ge(15) & ~d.stress,
             "prior_vix_ge25": d.stress, "prior_vix_ge25_omit_0407": d.stress & ~hit,
             "prior_vix_ge25_omit_2025h1": d.stress & d.fold.ne("fold_11")}
    if horizon == 5:
        masks.update({f"phase_{k}": d.position.mod(5).eq(k) for k in range(5)})
    for name, keep in masks.items():
        mask = np.asarray(keep)
        row = dict(target=target, model=model, sample=name, dates=mask.sum(),
                   date_pct=100*mask.mean(), loss_pct=d.loss_pct[mask].sum(),
                   mse=loss[mask].mean(), rmse=np.sqrt(loss[mask].mean()), bias=d.bias[mask].mean(),
                   rho_loss_pct=d.rho_loss_pct[mask].sum(), rho_rmse=np.sqrt(d.rho_mse[mask].mean()),
                   rho_bias=d.rho_bias[mask].mean())
        shares = 100*parts[mask].sum(axis=0)/loss[mask].sum()
        row.update(zip(COMPONENTS, shares))
        if name in ("all", "omit_2025h1", "omit_0407"):
            w = draws[:, mask]
            boot = 100*(w @ parts[mask])/(w @ loss[mask])[:, None]
            for key, values in zip(COMPONENTS, boot.T):
                row[key+"_lo"], row[key+"_hi"] = np.quantile(values, [.025,.975])
            naive, cross = cross_half_bias(e[mask], d.fold.to_numpy()[mask])
            row.update(naive_bias_pct=100*naive/row["mse"], across_halves_bias_pct=100*cross/row["mse"])
        rows.append(row)
    return d, rows, persistence(target, d, proj, horizon, draws)


def main():
    states = study.adaptive.market()
    results = [analyze(t, states) for t in study.TARGETS]
    csv(ROOT/"dates.csv", pd.concat([x[0] for x in results], ignore_index=True))
    summary = pd.DataFrame([row for x in results for row in x[1]])
    csv(ROOT/"summary.csv", summary)
    csv(ROOT/"persistence.csv", [row for x in results for row in x[2]])
    print(summary.loc[summary["sample"].eq("all")].round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
