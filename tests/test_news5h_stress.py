import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import news5h_stress as h


def toy():
    # First episode has two starts. The next window intersects spring even
    # though its forecast is issued before the episode's first day.
    days = pd.to_datetime(["2025-01-08", "2025-01-09", "2025-02-03", "2025-03-21", "2025-05-01"])
    p = pd.DataFrame({"forecast_date": days.repeat(4), "stock": list("ABCD") * 5,
                      "sector": list("XXYY") * 5, "target": "t2_etf", "fold": "fold_11",
                      "jump": np.repeat([True, True, False, True, True], 4),
                      "protected": [False, False, True, False] * 5})
    p["end_date"] = p.forecast_date + pd.Timedelta(days=5)
    p["actual_fisher_z"] = np.repeat([1., 1., .5, 2., 3.], 4)
    p["actual_correlation"] = np.tanh(p.actual_fisher_z)
    p["benchmark_z"] = 0.
    pred = p[[*h.run.frozen.KEY, "end_date", "protected"]].copy()
    pred["v1"] = 0.
    pred["today"] = [1., .5, 0., -.1] * 5
    pred["lag"] = [.2, .2, 0., .2] * 5
    for name in ["today", "lag"]:
        pred[h.REFIT + name] = pred[name].where(~h.run.spring(p)) * .3
    episodes = pd.DataFrame({"target": "t2_etf", "episode": [0, 1, 2],
                             "first": days[[0, 3, 4]], "last_start": days[[1, 3, 4]], "dates": [2, 1, 1]})
    episodes["last_end"] = episodes.last_start + pd.Timedelta(days=5)
    return p, pred, episodes


class StressChecks(unittest.TestCase):
    def test_boundaries_and_input_validation(self):
        p, q, episodes = toy()
        np.testing.assert_array_equal(h.membership(p, episodes), np.repeat([0, 0, -1, 1, 2], 4))
        h.validate(p, q, ["today", "lag"])
        with self.assertRaises(ValueError):
            h.membership(p, episodes.iloc[:-1])
        with self.assertRaises(ValueError):
            h.membership(p, episodes.assign(last_end=episodes.last_start))
        with self.assertRaises(AssertionError):
            h.validate(p, q.iloc[::-1].reset_index(drop=True), ["today"])
        with self.assertRaises(ValueError):
            h.validate(p, q.assign(today=1.), ["today"])
        with self.assertRaises(ValueError):
            h.validate(p, q.assign(refit_ex_spring__today=np.nan), ["today"])

    def test_omissions_are_directly_matched(self):
        p, q, episodes = toy()
        details, summary = h.episode_scores(p, q, episodes, ["today"])
        groups = h.membership(p, episodes)
        self.assertEqual(len(summary), 6)
        for row in summary.itertuples():
            use = p.jump if row.fit == "all" else p.jump & ~h.run.spring(p)
            self.assertEqual(row.starts, 4 if row.fit == "all" else 3)
            z = q.today if row.fit != "refit_ex_spring" else q.refit_ex_spring__today
            y = p.actual_fisher_z if row.scale == "z" else p.actual_correlation
            forecast = z if row.scale == "z" else np.tanh(z)
            loss = (forecast - y) ** 2
            ref = y ** 2
            self.assertAlmostEqual(row.gain, 100 * (1 - loss[use].mean() / ref[use].mean()))
            eq = lambda x: x[use].groupby(groups).mean().mean()
            self.assertAlmostEqual(row.equal_episode_gain, 100 * (1 - eq(loss) / eq(ref)))
            current = details[details.fit.eq(row.fit) & details.scale.eq(row.scale)]
            self.assertAlmostEqual(row.gain, current.contribution_pp.sum())
            for ep in current.itertuples():
                other = use & groups.ne(ep.episode)
                self.assertAlmostEqual(ep.other_jumps, 100 * (1 - loss[other].mean() / ref[other].mean()))

    def test_contribution_for_multiple_references(self):
        p, q, _ = toy()
        # Tiny calendar, so omit the production block generator here.
        with patch.object(h.run.evidence, "weights", return_value=np.ones((2, 5))):
            parts = h.components(p, q, {"v1": ["today", "lag"], "lag": ["today"]})
        self.assertEqual(len(parts), 3 * 2 * 4 * 3)
        selected = parts.query("period == 'all' and reference == 'lag' and scale == 'z'")
        self.assertEqual(set(selected.level), {"stock", "market", "industry"})
        old = (q.lag - p.actual_fisher_z).pow(2).sum()
        new = (q.today - p.actual_fisher_z).pow(2).sum()
        self.assertAlmostEqual(selected.gain_pp.sum(), 100 * (1 - new / old))


if __name__ == "__main__":
    unittest.main()
