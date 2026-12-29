import unittest

import numpy as np
import pandas as pd

from scripts.sector_selection_draws import shuffled_sets, uniform_ranks


class SectorDrawTests(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2024-01-02", periods=6)
        rows = []
        for day, universe, picks in zip(dates, ["ABC", "ABC", "ABC", "ACD", "A", "ABC"],
                                        ["AB", "AC", "AB", "CD", "A", "BC"]):
            for sector in universe:
                rows.append(("late" if day == dates[-1] else "early", day, sector, sector in picks))
        self.pairs = pd.DataFrame(rows, columns=["fold", "forecast_date", "sector", "selected"])
        self.selected = self.pairs.selected.to_numpy()

    def test_uniform_permutations_and_nested_samples(self):
        ranks = uniform_ranks(self.pairs, 1000, 123)
        self.assertEqual(ranks.shape, (1000, len(self.pairs)))
        self.assertTrue(np.issubdtype(ranks.dtype, np.integer))
        for positions in self.pairs.groupby("forecast_date").indices.values():
            sub = ranks[:, positions]
            labels = np.arange(1, len(positions) + 1)
            np.testing.assert_array_equal(np.sort(sub, axis=1), np.broadcast_to(labels, sub.shape))
            self.assertTrue(((sub <= 2).sum(axis=1) == min(2, len(positions))).all())
        self.assertTrue((ranks[:, :3] != ranks[:, 3:6]).any())
        self.assertGreater((ranks[:, :3] == 1).sum(axis=0).min(), 250)
        self.assertFalse(np.array_equal(ranks, uniform_ranks(self.pairs, 1000, 987)))

    def test_set_shuffle_preserves_sector_cooccurrences_and_strata(self):
        masks = shuffled_sets(self.pairs, self.selected, 80, 444)
        self.assertEqual(masks.dtype, bool)
        first = masks[:, :9].reshape(80, 3, 3)
        self.assertTrue((first.sum(axis=2) == 2).all())
        self.assertTrue((first.sum(axis=1) == [3, 2, 1]).all())
        self.assertTrue((masks[:, :9] != self.selected[:9]).any())
        # Remaining dates have another universe, a singleton, or another fold.
        self.assertTrue((masks[:, 9:] == self.selected[9:]).all())

    def test_draws_pair_across_models_and_row_orders(self):
        idx = np.random.default_rng(2).permutation(len(self.pairs))
        other = self.pairs.iloc[idx].copy()
        other.index = np.zeros(len(other))
        other["score"] = np.arange(len(other))
        np.testing.assert_array_equal(uniform_ranks(other, 50, 12),
                                      uniform_ranks(self.pairs, 50, 12)[:, idx])
        np.testing.assert_array_equal(shuffled_sets(other, self.selected[idx], 50, 12),
                                      shuffled_sets(self.pairs, self.selected, 50, 12)[:, idx])

    def test_invalid_keys_or_masks_fail(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            uniform_ranks(pd.concat([self.pairs, self.pairs.iloc[:1]]), 8, 1)
        mixed = self.pairs.copy()
        mixed.loc[0, "fold"] = "late"
        with self.assertRaisesRegex(ValueError, "multiple folds"):
            shuffled_sets(mixed, self.selected, 8, 1)
        with self.assertRaisesRegex(ValueError, "Missing"):
            uniform_ranks(self.pairs.assign(sector=None), 8, 1)
        with self.assertRaisesRegex(ValueError, "at least one"):
            uniform_ranks(self.pairs, 0, 1)
        for bad in (self.selected[:-1], self.selected[:, None], self.selected.astype(float)):
            with self.assertRaisesRegex(ValueError, "boolean"):
                shuffled_sets(self.pairs, bad, 8, 1)


if __name__ == "__main__":
    unittest.main()
