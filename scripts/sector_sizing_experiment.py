"""V7: keep v6's unadjusted top-three selection and vary only the relative sizes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import continuous_spread_data as data
from scripts import sector_risk_experiment as v6
from scripts import sector_risk_inference as inference
from scripts import sector_risk_rank as ranking
from scripts import sector_selection_experiment as v5
from scripts import sector_selection_random as batch
from scripts import session_hedge_experiment as v3


PROTOCOL = Path("config/spread_return_v7.json")
RESULTS = Path("experiments/spread_return/v7")
OUT = Path("outputs/spread_return/v7")


def inverse_shares(risks, cap):
    """One row per date with three picks. With a 50% cap at most one can breach."""
    if risks.ndim != 2 or risks.shape[1] != 3 or not .5 <= cap <= 1:
        raise ValueError("Expected three positions and a cap of at least half")
    shares = np.full_like(risks, 1 / 3, dtype=float)
    good = (np.isfinite(risks) & (risks > 0)).all(axis=1)
    inverse = 1 / risks[good]
    shares[good] = inverse / inverse.sum(axis=1, keepdims=True)
    rows, cols = np.where(shares > cap)
    shares[rows, cols] = 0.
    shares[rows] *= (1 - cap) / shares[rows].sum(axis=1, keepdims=True)
    shares[rows, cols] = cap
    np.testing.assert_allclose(shares.sum(axis=1), 1., atol=1e-14, rtol=0.)
    return shares


def size(pairs, unit, settings):
    if not pairs.forecast_date.is_monotonic_increasing or pairs.model.nunique() != 1:
        raise ValueError("Size one model in date order")
    weights = ranking.allocate(pairs, unit, ["net"])
    eligible = pairs.available.ge(3) & (weights["net"] > 0)
    indices = np.flatnonzero(eligible).reshape(-1, 3)
    dates = pairs.forecast_date.to_numpy()[indices]
    if not (dates == dates[:, :1]).all():
        raise ValueError("Selected trades span dates")
    for name, metric in settings["metrics"].items():
        risk = pairs[metric].to_numpy()[indices]
        shares = inverse_shares(risk, settings["max_share"])
        amount = weights["net"].copy()
        amount[indices] *= 3 * shares
        weights[name] = amount
    ranking.validate(pairs, unit, weights)
    return weights, indices


def permute(pairs, target, indices, settings):
    """Permute gross dollars, converting back to stock dollars with the receiving hedge."""
    rng = np.random.default_rng(settings["seed"])
    gross = target * pairs.gross_factor.to_numpy()
    paths = np.broadcast_to(gross, (settings["paths"], len(pairs))).copy()
    paths[:, indices] = rng.permuted(paths[:, indices], axis=2)
    return paths / pairs.gross_factor.to_numpy()


def study(name, spec, cfg, unit, panel, paths, prices, sessions, prior):
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    source = v6.OUT / name
    pairs = pd.read_parquet(v6.verified(source / "candidates.parquet", prior))
    saved = pd.read_parquet(v6.verified(source / "daily_returns.parquet", prior))
    calendar = data.study_calendar(cfg, name, sessions)
    paths = paths[paths.fold.isin(calendar.fold.unique())]
    days, attribution, profiles, controls, orders, errors = [], [], [], [], [], []
    for model in "AB":
        block = pairs[pairs.model.eq(model)].reset_index(drop=True)
        weights, indices = size(block, unit, spec["sizing"])
        np.testing.assert_allclose(weights["net"], block.size_net, atol=1e-14, rtol=0.)
        daily, sectors, allocation, error = v6.portfolios(
            block, weights, panel, paths, prices, sessions, calendar, cfg, folder
        )
        keys = ["fold", "forecast_date", "model", "sector", "long", "short", "benchmark", "hedge"]
        orders.append(block[keys].assign(**{f"size_{k}": v for k, v in weights.items()}))
        errors.append(error)
        attribution.append(sectors.assign(model=model))
        profiles.append(allocation.assign(model=model))
        days.append(daily.assign(model=model))
        randomized = permute(block, weights["inverse_vol"], indices, spec["control"])
        v5.check_controls(block, randomized, weights["inverse_vol"])
        simulated = batch.simulate(block, randomized, prices, sessions, calendar, cfg)
        controls.append(dict(v5.random_summary("random3", "inverse_vol", simulated,
                             daily[daily.variant.eq("inverse_vol")], cfg), model=model))
        days.append(calendar.assign(variant="random3", model=model,
                                    **{k: v.mean(axis=0) for k, v in simulated.items()}))
        del simulated, randomized
    daily = pd.concat(days, ignore_index=True)
    daily.to_parquet(folder / "daily_returns.parquet", index=False)
    pd.concat(orders, ignore_index=True).to_parquet(folder / "orders.parquet", index=False)
    checks = {"max_batch_error": max(errors),
              "max_v6_error": v3.check_archive(daily[daily.variant.eq("net")], saved, "net")}
    sector = pd.concat(attribution, ignore_index=True)
    overview, portfolio = v6.performance(daily[daily.variant.ne("random3")], sector, pairs, cfg)
    tests = inference.comparisons(daily, cfg, ["net", *spec["sizing"]["metrics"], "all", "random3"])
    print(name, overview[["model", "variant", "annualized_net", "net_sharpe", "through_2025",
                          "annualized_volatility", "max_drawdown_on_reference"]].round(5).to_string(index=False),
          sep="\n", flush=True)
    return checks, {"overview": overview, "portfolio": portfolio, "comparisons": tests,
                    "controls": pd.DataFrame(controls), "sectors": sector,
                    "selection": pd.concat(profiles, ignore_index=True)}


def main():
    data._verify(PROTOCOL, PROTOCOL.with_suffix(".sha256").read_text().split()[0])
    spec = json.loads(PROTOCOL.read_bytes())
    path = Path(spec["source"]["manifest"])
    data._verify(path, spec["source"]["manifest_sha256"])
    prior = json.loads(path.read_bytes())
    data._verify(v6.PROTOCOL, prior["protocol_sha256"])
    for file, digest in prior["sha256"].items():
        if file.endswith(".py"):
            data._verify(Path(file), digest)
    _, _, cfg, unit, panel, paths, prices, sessions, studies = v6.load_inputs()
    tables, checks = {}, {}
    for name in studies:
        checks[name], frames = study(name, spec, cfg, unit, panel, paths, prices, sessions, prior)
        for key, frame in frames.items():
            tables.setdefault(key, []).append(frame.assign(study=name))
    tables = {k: pd.concat(frames, ignore_index=True) for k, frames in tables.items()}
    v6.save_tables(tables, RESULTS, OUT, PROTOCOL, [Path("scripts/sector_sizing_experiment.py")],
                   {"checks": checks})


if __name__ == "__main__":
    main()
