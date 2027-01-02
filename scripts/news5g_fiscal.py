"""5G. Transfer a Massive company-mention correction to the short Fiscal.ai overlap."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import news5_alpaca as feed, news5g_eval as run
from scripts.forecast_transfer import common, csv

ROOT = run.ROOT / "fiscal"
OUT = run.OUT / "fiscal"
KEY = run.KEY
DAY = run.DATE
DAILY = feed.ROOT / "daily.csv"
TIMING = feed.ROOT / "earnings.csv"
MATCHED = feed.LOCAL / "matched.parquet"
AUDIT = feed.ROOT / "audit.json"
ARMS = ["combined", "issuer", "strict", "no_stale", "early"]


def source_flags(articles, timing, grid, aliases):
    """Stress the second feed alone. Retain the 5F duplicate decisions as of 09:00."""
    a = articles.loc[~articles.cross & ~articles.internal].copy()
    cutoff = (a[DAY] + pd.Timedelta(hours=9)).dt.tz_localize(feed.cov.ZONE)
    if (a.key.duplicated().any() or (a.updated < a.created).any() or not a.updated.lt(cutoff).all()):
        raise ValueError("Invalid Fiscal.ai version or cutoff")
    stale = a.key.isin(timing.loc[timing.lag_hours.gt(72), "id"])
    early = a.updated.lt(cutoff - pd.Timedelta(hours=1))
    stocks = set(grid.stock)
    a["names"] = [{t for t in stocks if feed.cov.has_name(body, t, aliases) and feed.check_firm(t, body)}
                  for body in (a.title + "\n" + a.excerpt)]
    result = grid[KEY].copy()
    stats = []
    for name, mask in [("combined", a.key.notna()), ("no_stale", ~stale), ("early", early)]:
        links = feed.firm_days(a, mask, "names", stocks)
        result[name] = [key in links for key in zip(grid[DAY], grid.stock)]
        stats.append(dict(method=name, articles=int(mask.sum()), linked=int(result[name].sum()),
                          additional=int((result[name] & ~grid.massive).sum())))
    np.testing.assert_array_equal(result.combined, grid.alpaca_clean)
    result["issuer"] = grid.issuer_screen
    result["strict"] = grid.strict
    for name in ARMS:
        result[name] |= grid.massive
    result["legacy"] = grid.massive
    np.testing.assert_array_equal(result.combined, grid.union)
    return result, stats


def load():
    files = [feed.ROUTING, DAILY, MATCHED, TIMING, feed.cov.TARGETS, feed.cov.RULES,
             Path("scripts/news5_alpaca.py")]
    hashes = json.loads(AUDIT.read_bytes())["files"]
    for path in files:
        if common.sha256_file(path) != hashes[path.as_posix()]:
            raise ValueError("Changed 5F source " + str(path))
    daily = pd.read_csv(DAILY, parse_dates=[DAY])
    timing = pd.read_csv(TIMING)
    matched = pd.read_parquet(MATCHED)
    targets = feed.cov.d2.load_targets(feed.cov.TARGETS)
    aliases = feed.cov.d2.build_aliases(targets, feed.cov.d2.load_static_rules(feed.cov.RULES, targets))
    flags, stats = source_flags(matched, timing, daily, aliases)
    history = pd.read_parquet(feed.ROUTING, columns=KEY + ["visible"])
    if history.visible.isna().any() or history.duplicated(KEY).any():
        raise ValueError("Bad Massive history")
    history["named"] = history.pop("visible").gt(0)
    if len(flags) != 1230 or flags[DAY].nunique() != 41 or flags.duplicated(KEY).any():
        raise ValueError("Incomplete 5F overlap")
    return history, flags, stats, files + [AUDIT]


def transfer(p, history, flags):
    """Change visibility at prediction time only, never in past training rows."""
    all_days = p.merge(history, on=KEY, how="left", validate="1:1")
    if all_days.named.isna().any():
        raise ValueError("Missing baseline visibility")
    sample = all_days[DAY].between(feed.START, feed.END)
    d = all_days.loc[sample].merge(flags, on=KEY, how="left", validate="1:1")
    if d.isna().any().any() or not d.legacy.eq(d.named).all():
        raise ValueError("Different stock-day coverage or source definition")
    x = all_days[["named"]].to_numpy(float)
    # The binary slope applies equally to all stocks. Evaluate both states with
    # identical Massive-only training observations and apply the observed flag below.
    correction = {}
    full = {}
    for value in (0, 1):
        swapped = x.copy()
        swapped[sample, 0] = value
        raw, fits = run.walk(all_days, x, forecast_x=swapped)
        correction[value] = np.clip(.5 * raw[sample], -run.CAP, run.CAP)
        full[value] = np.clip(raw[sample], -run.CAP, run.CAP)
    logs = fits[fits.month.isin(d[DAY].dt.strftime("%Y-%m"))].copy()
    if not logs.ready.all() or not logs.last_label.lt(logs.first_test).all():
        raise ValueError("Incomplete training period")
    logs["target"] = d.target.iat[0]
    for month in logs.month:
        ix = d[DAY].dt.strftime("%Y-%m").eq(month) & ~d.protected
        for value in (0, 1):
            delta = correction[value][ix]
            np.testing.assert_allclose(delta, delta[0], rtol=0, atol=1e-14)
            logs.loc[logs.month.eq(month), f"shift_{value}"] = delta[0]
    forecast = d[["target", "fold", *KEY, "protected", "actual_fisher_z", "actual_correlation"]].copy()
    forecast["v1"] = d.benchmark_z
    coverage = []
    for field in ["legacy", *ARMS]:
        col = "massive" if field == "legacy" else field
        added = d[field] & ~d.named
        if (d.named & ~d[field]).any():
            raise ValueError("Union lost a Massive name")
        forecast[col] = forecast.v1 + np.where(d[field], correction[1], correction[0])
        unchanged = d.protected | ~added
        np.testing.assert_array_equal(forecast.loc[unchanged, col], forecast.loc[unchanged, "massive"])
        np.testing.assert_array_equal(forecast.loc[d.protected, col], forecast.loc[d.protected, "v1"])
        if col in ("massive", "combined"):
            alt = "full_" + col
            forecast[alt] = forecast.v1 + np.where(d[field], full[1], full[0])
            np.testing.assert_array_equal(forecast.loc[unchanged, alt], forecast.loc[unchanged, "full_massive"])
            np.testing.assert_array_equal(forecast.loc[d.protected, alt], forecast.loc[d.protected, "v1"])
        coverage.append(dict(target=d.target.iat[0], model=col, rows=len(d), dates=d[DAY].nunique(),
                             protected=int(d.protected.sum()), named=int(d[field].sum()), added=int(added.sum()),
                             added_unprotected=int((added & ~d.protected).sum()),
                             changed=int(forecast[col].ne(forecast.massive).sum())))
    standard, _ = run.walk(all_days, x)
    np.testing.assert_allclose(forecast.massive, forecast.v1 + np.clip(.5 * standard[sample], -run.CAP, run.CAP),
                               rtol=0, atol=1e-14)
    return forecast, logs, coverage


def attribution(d):
    """Split the main paired squared-loss difference into daily level and within-day terms."""
    for scale, transform, actual in [("z", lambda x: x, d.actual_fisher_z),
                                     ("rho", np.tanh, d.actual_correlation)]:
        error = transform(d.massive) - actual
        delta = transform(d.combined) - transform(d.massive)
        # Only unprotected stocks participate in the common level on each date.
        level = delta.where(~d.protected).groupby(d[DAY]).transform("mean").where(~d.protected, 0.)
        denominator = error.pow(2).sum()
        def contribution(shift):
            return -100 * (2 * error * shift + shift.pow(2)).sum() / denominator
        total = contribution(delta)
        daily = contribution(level)
        within = contribution(delta - level)
        np.testing.assert_allclose(total, daily + within, atol=1e-12, rtol=0)
        changed = delta.ne(0)
        yield dict(target=d.target.iat[0], scale=scale, changed=int(changed.sum()),
                   prior_bias=error.loc[changed].mean(), mean_shift=delta.loc[changed].mean(),
                   daily_contribution=daily, within_contribution=within, gain=total)


def main():
    history, flags, stats, files = load()
    files += [Path("scripts/news5g_fiscal.py"), Path("scripts/news5g_eval.py"),
              Path("scripts/forecast_evidence.py"), run.SELECTION, run.frozen.MANIFEST]
    comparisons = {"vs_v1": [(k, "v1") for k in ["massive", *ARMS]],
                   "added_source": [(k, "massive") for k in ARMS],
                   "full": [("full_massive", "v1"), ("full_combined", "v1"),
                            ("full_combined", "full_massive")]}
    scores, logs, metrics, coverage, monthly, decomposition = [], [], [], [], [], []
    for target in run.frozen.CHOICES:
        d, fits, info = transfer(run.panel(target), history, flags)
        n = 41 if target.startswith("t1") else 37
        if len(d) != n * 30 or d[DAY].nunique() != n or not d.groupby(DAY).size().eq(30).all():
            raise ValueError("Pilot sample changed")
        path = OUT / (target + ".parquet")
        common.atomic_parquet(path, d)
        files.extend([path, run.LABELS / (target + ".parquet"), run.frozen.DATA / (target + ".csv")])
        scores_i, metrics_i = run.evidence.evaluate(d, comparisons, "fiscal")
        scores.append(scores_i)
        metrics.append(metrics_i)
        logs.append(fits)
        coverage.extend(info)
        decomposition.extend(attribution(d))
        for month, group in d.groupby(d[DAY].dt.strftime("%Y-%m")):
            for model in ["combined", "massive"]:
                err = group[model] - group.actual_fisher_z
                ref = "massive" if model == "combined" else "v1"
                base = group[ref] - group.actual_fisher_z
                monthly.append(dict(target=target, month=month, model=model, reference=ref,
                                    rows=len(group), gain=100 * (1 - err.pow(2).sum() / base.pow(2).sum())))
    scores = pd.concat(scores, ignore_index=True)
    for name, table in [("coverage", coverage), ("screens", stats), ("scores", scores),
                        ("attribution", decomposition),
                        ("metrics", pd.concat(metrics)), ("training", pd.concat(logs)), ("months", monthly)]:
        path = ROOT / (name + ".csv")
        csv(path, table)
        files.append(path)
    common.atomic_json(ROOT / "audit.json", dict(files={p.as_posix(): common.sha256_file(p) for p in files},
                       first_receipt_verified=False, training_source="Massive", additional_source="Fiscal.ai"))
    print(scores.loc[scores.model.isin(["combined", "massive"]),
                     ["target", "scale", "model", "reference", "gain", "lo", "hi"]].round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
