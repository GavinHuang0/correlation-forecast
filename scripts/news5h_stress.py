"""Check 5H predictions against frozen jump episodes and decompose their changes.

These diagnostics never train or select forecasts. Industry is the part of
an adjustment shared by a sector after subtracting the market-wide mean.
It does not identify which news caused that adjustment.
"""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import news5g_attribution as attribution, news5g_eval as run
from scripts.forecast_transfer import common, csv
from scripts.news5g_episodes import EPISODES


ROOT = run.ROOT.parent / "relative"
PREDICTIONS = run.OUT.parent / "relative/predictions.parquet"
MODELS = [
    "direct_relative", "direct_breadth", "direct_combined", "direct_lag", "direct_joint",
    "direct_wrong", "direct_past", "emb_combined", "qwen_combined",
    "hybrid_relative", "hybrid_breadth", "hybrid_combined", "hybrid_lag", "hybrid_joint",
    "hybrid_wrong", "hybrid_past",
]
PAIRS = {"v1": MODELS, "direct_lag": ["direct_joint"], "hybrid_lag": ["hybrid_joint"]}
REFIT = "refit_ex_spring__"


def membership(p, episodes):
    """Map only jump starts to the frozen boundaries, including overlapping starts."""
    if (episodes.episode.duplicated().any() or p.target.nunique() != 1
            or not episodes.target.eq(p.target.iat[0]).all()
            or p.groupby("forecast_date").jump.nunique().ne(1).any()):
        raise ValueError("Ambiguous target or episode labels")
    groups = pd.Series(-1, index=p.index)
    for row in episodes.itertuples():
        use = p.jump & p.forecast_date.between(row.first, row.last_start)
        starts = p.loc[use, "forecast_date"]
        if (row.episode < 0 or groups[use].ge(0).any() or starts.nunique() != row.dates
                or starts.min() != row.first or starts.max() != row.last_start
                or p.loc[use, "end_date"].max() != row.last_end):
            raise ValueError("Inconsistent jump episode")
        groups.loc[use] = row.episode
    if not groups.ge(0).equals(p.jump):
        raise ValueError("Jump starts without episodes")
    return groups


def episode_scores(p, pred, episodes, models):
    """Percentage MSE reductions vs v1. Omissions within a fit change scoring only."""
    groups = membership(p, episodes)
    no_spring = p.jump & ~run.spring(p)
    details, summaries = [], []
    for fit, mask in [("all", p.jump), ("omit_spring", no_spring), ("refit_ex_spring", no_spring)]:
        prefix = REFIT if fit == "refit_ex_spring" else ""
        cols = [prefix + m for m in models]
        z = pred.loc[mask, ["v1", *cols]].set_axis(["v1", *models], axis=1)
        selected = groups[mask]
        if selected.nunique() < 2 or not np.isfinite(z).all().all():
            raise ValueError("Insufficient jump episodes or forecasts")
        info = p.loc[mask].groupby(selected).agg(
            first=("forecast_date", "min"), last_end=("end_date", "max"), starts=("forecast_date", "nunique"))
        for scale, forecast, y in [("z", z, p.actual_fisher_z), ("rho", np.tanh(z), p.actual_correlation)]:
            loss = forecast.sub(y[mask], axis=0).pow(2)
            by_episode = loss.groupby(selected).sum()
            means = loss.groupby(selected).mean().mean()
            base = by_episode.v1
            total = by_episode.sum()
            if not base.gt(0).all():
                raise ValueError("Zero benchmark loss on a jump episode")
            for model in models:
                gain = 100 * (1 - by_episode[model] / base)
                omit = 100 * (1 - (total[model] - by_episode[model]) / (total.v1 - base))
                contributions = 100 * (base - by_episode[model]) / total.v1
                pooled = 100 * (1 - total[model] / total.v1)
                np.testing.assert_allclose(contributions.sum(), pooled, atol=1e-10)
                tag = dict(target=p.target.iat[0], scale=scale, model=model, fit=fit)
                details.append(info.assign(**tag, episode=info.index, gain=gain,
                                           other_jumps=omit, contribution_pp=contributions))
                summaries.append(dict(**tag, episodes=len(info), starts=info.starts.sum(),
                                      wins=int(gain.gt(1e-9).sum()), unchanged=int(gain.abs().le(1e-9).sum()),
                                      gain=pooled, equal_episode_gain=100 * (1 - means[model] / means.v1),
                                      worst_omission=omit.min(), best_omission=omit.max()))
    return pd.concat(details, ignore_index=True), pd.DataFrame(summaries)


def components(p, pred, pairs):
    """Market, industry and stock contributions sum to the paired overall gain."""
    parts = []
    for ref, models in pairs.items():
        z = pred[[ref, *models]]
        for scale, y in [("z", p.actual_fisher_z), ("rho", p.actual_correlation)]:
            block = attribution.breakdown(p, z, models, ref, scale)
            forecast = z if scale == "z" else np.tanh(z)
            loss = forecast.sub(y, axis=0).pow(2)
            for period, use in [("all", p.jump.notna()), ("jump", p.jump), ("nonjump", ~p.jump),
                                ("no_spring", ~run.spring(p))]:
                totals = loss.loc[use].sum()
                expected = 100 * (1 - totals[models] / totals[ref])
                actual = block[block.period.eq(period)].groupby("model").gain_pp.sum()
                np.testing.assert_allclose(actual.loc[models], expected, atol=1e-9, rtol=0)
            parts.append(block)
    return pd.concat(parts, ignore_index=True)


def validate(p, pred, models):
    """Check keys, benchmark and protected rows before measuring the differences."""
    fields = [*run.frozen.KEY, "end_date", "protected"]
    pd.testing.assert_frame_equal(p[fields], pred[fields], check_dtype=False)
    np.testing.assert_array_equal(pred.v1, p.benchmark_z)
    for prefix, use in [("", p.jump.notna()), (REFIT, ~run.spring(p))]:
        z = pred.loc[use, [prefix + m for m in models]]
        if not np.isfinite(z).all().all():
            raise ValueError("Missing predictions")
        if z.sub(pred.v1[use], axis=0).loc[p.protected[use]].ne(0).any().any():
            raise ValueError("Earnings protection changed")


def main():
    frozen = json.loads((EPISODES.parent / "audit.json").read_bytes())["files"]
    if common.sha256_file(EPISODES) != frozen[EPISODES.as_posix()]:
        raise ValueError("Changed episode definitions")
    episodes = pd.read_csv(EPISODES, parse_dates=["first", "last_start", "last_end"])
    cases = episodes.query("model == 'registered' and scale == 'z'")
    archive = pd.read_parquet(PREDICTIONS)
    if len(archive) != 59160 or archive.duplicated(run.frozen.KEY).any():
        raise ValueError("Incomplete prediction grid")
    records = {"episodes": [], "episode_summary": [], "attribution": []}
    for target in run.frozen.CHOICES:
        p = run.panel(target)
        pred = archive[archive.target.eq(target)].sort_values(run.KEY).reset_index(drop=True)
        validate(p, pred, MODELS)
        rows, summary = episode_scores(p, pred, cases[cases.target.eq(target)], MODELS)
        records["episodes"].append(rows)
        records["episode_summary"].append(summary)
        records["attribution"].append(components(p, pred, PAIRS))
    for name, frames in records.items():
        table = pd.concat(frames, ignore_index=True)
        csv(ROOT / (name + ".csv"), table)
        print(name, len(table))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
