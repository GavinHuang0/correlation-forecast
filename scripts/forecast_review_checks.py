"""Cross-run alignment, block length sensitivity and half-year omissions. No fitting."""

import numpy as np
import pandas as pd

from scripts.forecast_quant_audit import ROOT, block_totals

LOCAL = ROOT / "outputs/forecast_review"
REPORT = ROOT / "experiments/forecast_review"
ID = ["fold", "target", "forecast_date", "sector", "stock"]


def aligned(frame, other, columns):
    keys = ID + ["actual_fisher_z", "actual_correlation"]
    result = frame.merge(other[keys + list(columns)].rename(columns=columns),
                         on=keys, how="outer", validate="one_to_one", indicator=True)
    if not result.pop("_merge").eq("both").all():
        raise ValueError("Different outcomes or prediction keys")
    return result


def stress(frame, pairs, actual="actual_fisher_z"):
    names = sorted({label for pair in pairs for label in pair})
    loss = frame[names].sub(frame[actual], axis=0).pow(2)
    if not np.isfinite(loss.to_numpy()).all() or not frame.groupby("forecast_date").size().eq(30).all():
        raise ValueError("Incomplete prediction set")
    daily = loss.groupby([frame.fold, frame.forecast_date]).sum()
    folds = daily.groupby("fold").sum()
    omit = folds.rsub(folds.sum(), axis=1)
    for length in (5, 10, 20, 40):
        sims = pd.DataFrame(block_totals(daily, block=length), columns=names)
        for model, ref in pairs:
            l, h = np.percentile(100 * (1 - sims[model] / sims[ref]), [2.5, 97.5])
            retained = 100 * (1 - omit[model] / omit[ref])
            yield dict(target=frame.target.iloc[0], scale=actual, model=model, reference=ref,
                       block=length, gain_pct=100 * (1 - daily[model].sum() / daily[ref].sum()),
                       lower95=l, upper95=h, worst_omission=retained.idxmin(),
                       min_gain_pct=retained.min(), max_gain_pct=retained.max())


def main():
    rows = []
    reports = pd.read_parquet(LOCAL / "reports/predictions.parquet")
    quant = pd.read_parquet(LOCAL / "quant/predictions.parquet")
    news = pd.read_parquet(LOCAL / "news/predictions.parquet")
    joined = aligned(reports, quant, {"predicted_fisher_z": "anchor", "raw_taylor": "taylor"})
    joined = aligned(joined, news, {"lexical": "text_check", "base": "news_base"})
    if not (np.array_equal(joined.base, joined.anchor) and np.array_equal(joined.base, joined.news_base)
            and np.allclose(joined.lexical, joined.text_check, atol=1e-12, rtol=0)):
        raise ValueError("Inconsistent anchor or text correction")
    for target, frame in joined.groupby("target"):
        pairs = [("joint", "base"), ("reports", "base"), ("reports", "placebo"),
                 ("stock_reports", "base"), ("joint", "stock_reports"), ("joint", "stock_lexical")]
        if target == "t2_etf":
            for name in ("xgb", "ensemble"):
                c6 = pd.read_parquet(LOCAL / "c6" / f"{name}_predictions.parquet")
                frame = aligned(frame, c6, {"c6": name + "_c6"})
                pairs.extend([(model, name + "_c6") for model in ("joint", "stock_reports", "reports")])
            pairs.append(("xgb_c6", "base"))
        rows.extend(stress(frame, pairs))
        raw = frame.assign(inverse=np.tanh(frame.base))
        rows.extend(stress(raw, [("taylor", "inverse")], actual="actual_correlation"))
    stats = pd.DataFrame(rows)
    stats.to_csv(REPORT / "sensitivity.csv", index=False, float_format="%.8f")
    print(stats.query("target == 't2_etf' and block == 20").to_string(index=False))


if __name__ == "__main__":
    main()
