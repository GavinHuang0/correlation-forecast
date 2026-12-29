"""Post-hoc top-three checks prompted by v5's main-sample sensitivity results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import continuous_spread_data as data
from scripts import continuous_spread_experiment as accounting
from scripts import sector_selection as selection
from scripts import sector_selection_draws as draws
from scripts import sector_selection_experiment as v5
from scripts import sector_selection_inference as inference
from scripts import sector_selection_random as random_books
from scripts.build_bollerslev_core_features import sha256_file
from scripts.spread_return_experiment import write_json


def audit(name, cfg, spec, unit, pairs, prices, sessions):
    calendar = data.study_calendar(cfg, name, sessions)
    controls = spec["controls"]
    count, seed = controls["paths"], controls["seed"]
    prior = pd.read_parquet(v5.OUT / name / "daily_returns.parquet")
    extra, diagnostics = [], []
    for model in "AB":
        block = pairs[pairs.model.eq(model)].reset_index(drop=True)
        size = selection.weights(block, unit, [2, 3])["top3"]
        sector_slots = np.minimum(3, block.available.to_numpy())
        entry = unit * block.available.to_numpy() / sector_slots / block.gross_factor.to_numpy()
        target = random_books.simulate(block, size[None], prices, sessions, calendar, cfg)
        actual = calendar.assign(**{key: values[0] for key, values in target.items()})
        actual = actual.assign(model=model, variant="top3")
        extra.append(actual)
        for label in ["random3", "shuffled3"]:
            if label == "random3":
                mask = draws.uniform_ranks(block, count, seed) <= sector_slots
            else:
                mask = draws.shuffled_sets(block, size > 0, count, seed + 1)
            weights = mask * entry
            v5.check_controls(block, weights, size)
            sims = random_books.simulate(block, weights, prices, sessions, calendar, cfg)
            record = v5.random_summary(label, "top3", sims, actual, cfg)
            diagnostics.append(dict(record, model=model))
            daily = calendar.assign(**{col: values.mean(axis=0) for col, values in sims.items()})
            extra.append(daily.assign(model=model, variant=label))
            del sims
    extension = pd.concat(extra, ignore_index=True)
    if name == "primary":
        keys = ["model", "variant", "fold", "trade_date"]
        variants = ["top3", "random3"]
        for variant in variants:
            saved = prior[prior.variant.eq(variant)].set_index(keys).sort_index()
            check = extension[extension.variant.eq(variant)].set_index(keys).sort_index()
            pd.testing.assert_index_equal(check.index, saved.index)
            np.testing.assert_allclose(check.net_return, saved.net_return, atol=1e-12, rtol=0.)
        prior = prior[~prior.variant.isin(variants)]
    daily = pd.concat([prior, extension], ignore_index=True)
    tests = inference.comparisons(daily, cfg)
    tests = tests[tests.candidate.str.endswith("_top3")]
    trades = extension[extension.variant.eq("top3")]
    portfolio = accounting.performance(trades, cfg)
    return {"comparisons": tests, "overview": v5.overview(trades, portfolio, pairs, cfg),
            "controls": pd.DataFrame(diagnostics)}


def main():
    spec, cfg, unit, _, _, prices, sessions, studies = v5.load_inputs()
    output = v5.RESULTS / "exploratory_top3"
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((v5.RESULTS / "manifest.json").read_bytes())
    tables = {}
    for name, (pairs, _) in studies.items():
        path = v5.OUT / name / "daily_returns.parquet"
        data._verify(path, manifest["sha256"][path.as_posix()])
        for key, table in audit(name, cfg, spec, unit, pairs, prices, sessions).items():
            tables.setdefault(key, []).append(table.assign(study=name))
    for key, frames in tables.items():
        pd.concat(frames, ignore_index=True).to_csv(
            output / f"{key}.csv", index=False, float_format="%.12g", lineterminator="\n"
        )
    files = [*output.glob("*.csv"), v5.RESULTS / "manifest.json", Path(__file__).relative_to(Path.cwd())]
    write_json(output / "manifest.json", {
        "status": "Exploratory top-three diagnostics added after seeing the main result.",
        "sha256": {p.as_posix(): sha256_file(p) for p in sorted(files)},
    })


if __name__ == "__main__":
    main()
