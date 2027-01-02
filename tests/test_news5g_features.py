import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import news5g_features as fg


def fixture():
    day = pd.Timestamp("2025-04-02")
    grid = pd.DataFrame([{fg.DAY: d, "sector": "A", "stock": s}
                         for d in (day, day + pd.Timedelta(days=1)) for s in ("A", "B", "C", "D")])
    # Two selected stories and an exact copy. An additional market story has no assignments.
    rows = []
    for i, (article, key, names, overnight) in enumerate([
            ("one", "one", "ABC", False), ("copy", "one", "ABC", True), ("two", "two", "A", True)]):
        for s in "ABCD":
            rows.append(dict(forecast_date=day, stock=s, sector="A", article_id=article, extract_id=key,
                             visible=s in names, peer_visible=len(set(names) - {s}) > 0,
                             peers_seen=len(set(names) - {s}), afterclose=overnight, copy=i == 1,
                             old_named=i == 2 and s == "A", old_peer=i == 2 and s != "A"))
    articles = pd.DataFrame([
        dict(forecast_date=day, extract_id=key, selected=key != "three", afterclose=key != "one",
             market_candidate=key != "two", market_candidate_first=key != "two", primary=True)
        for key in ("one", "two", "three")])
    firms = pd.DataFrame(dict(extract_id=["one", "one", "one", "two"], stock=["A", "B", "C", "A"],
                              p_central=[.4, .1, .9, .2]))
    scores = articles[["extract_id"]].copy()
    scores[fg.EVENT] = np.array([[.5, .5, 0, 0], [.1, .3, .6, 0], [.2, 0, .8, 0]])
    scores[fg.SCOPE] = np.array([[0, .9, .1, 0], [1, 0, 0, 0], [0, 0, .8, .2]])
    scores[fg.STATUS] = np.array([[.8, .2, 0], [.6, .1, .3], [.2, .5, .3]])
    flags = grid.drop(columns="sector").assign(other=True, results=False, scheduled=False,
                                                  specific=True, overnight_specific=True)
    return grid, pd.DataFrame(rows), articles, firms, scores, flags


class NewsFeatures(unittest.TestCase):
    def test_counts_roles_and_timing(self):
        g, x, a, *_ = fixture()
        out = fg.counts(g, x, a[a.market_candidate_first])
        self.assertTrue(out.n_raw.iloc[:4].eq(3).all())
        self.assertTrue(out.n_dedup.iloc[:4].eq(2).all())
        self.assertEqual(out.loc[0, "n_legacy_issuer"], 1)
        self.assertEqual(out.loc[0, "n_issuer"], 2)
        self.assertEqual(out.loc[0, "n_issuer_overnight"], 1)
        self.assertEqual(out.loc[0, "n_peer"], 1)
        self.assertEqual(out.loc[0, "n_peer_overnight"], 0)
        self.assertEqual(out.loc[3, "n_issuer"], 0)
        self.assertEqual(out.loc[3, "n_peer"], 2)
        self.assertTrue(out.iloc[4:].eq(0).all().all())
        self.assertTrue(out.n_selected_market.iloc[:4].eq(1).all())
        self.assertTrue(out.n_market.iloc[:4].eq(2).all())

    def test_exclusions_apply_before_every_matched_aggregation(self):
        g, x, a, _, _, flags = fixture()
        d, sets, _, remaining, broad = fg.controls(g, a, x, ["one"], flags)
        self.assertEqual(set(remaining.extract_id), {"two"})
        self.assertEqual(set(broad.extract_id), {"three"})
        self.assertEqual(d.loc[1, "visible_issuer"], 0)
        self.assertEqual(d.loc[1, "visible_issuer_all"], 1)
        self.assertEqual(d.loc[1, "n_issuer_earlier"], 0)
        self.assertEqual(d.loc[1, "n_issuer_earlier_all"], np.log(2.))
        np.testing.assert_allclose(d.n_raw.iloc[:4], np.log(2.))
        self.assertTrue(d.n_selected_market.eq(0).all())
        self.assertFalse(set(sets["timing"]) & set(sets["timing_all"]))

    def test_peer_average_excludes_own_and_preserves_empty_names(self):
        _, x, _, firms, *_ = fixture()
        issuer, peer = fg.relevance(x, firms.sample(frac=1, random_state=1))
        np.testing.assert_allclose(issuer[:4], [.4, .1, .9, 0])
        np.testing.assert_allclose(peer[:4], [.5, .65, .25, 1.4 / 3])
        np.testing.assert_allclose(peer[-4:], [0, .2, .2, .2])
        with self.assertRaises(ValueError):
            fg.relevance(x, firms.iloc[:-1])

    def test_matched_event_features_retain_identical_queues(self):
        g, x, a, firms, scores, _ = fixture()
        m = a[a.market_candidate_first]
        legacy = scores.loc[scores.extract_id.ne("three"), [fg.ID] + fg.EVENT]
        fg.check_scores(a, x, legacy, None)
        fg.check_scores(a, x, scores, firms)
        old, event, *_ = fg.semantics(g, x, m, legacy, None, "w17")
        full, matched, expanded, rel, attrs = fg.semantics(g, x, m, scores, firms, "hybrid")
        np.testing.assert_allclose(old[event], full[matched])
        self.assertEqual((len(expanded), len(rel), len(attrs)), (9, 2, 6))
        self.assertAlmostEqual(full.loc[0, "hybrid_market_event_M"], np.log1p(.8))
        self.assertEqual(full.loc[0, "hybrid_market_selected_event_M"], 0)
        self.assertAlmostEqual(full.loc[0, "hybrid_issuer_central_issuer"], np.log1p(.6))
        self.assertAlmostEqual(full.loc[0, "hybrid_peer_central_peer"], np.log1p(.5))
        self.assertAlmostEqual(full.loc[0, "hybrid_market_status_F"], np.log1p(1))
        self.assertTrue(full.iloc[4:].eq(0.).all().all())

    def test_zero_and_invalid_scores_are_distinct(self):
        _, x, a, firms, scores, _ = fixture()
        fg.check_scores(a, x, scores, firms.assign(p_central=0.))
        for bad in [scores[:-1], scores.assign(status_F=0), scores.assign(event_M=np.nan),
                    pd.concat([scores, scores])]:
            with self.assertRaises(ValueError):
                fg.check_scores(a, x, bad, firms)
        for bad in [firms[:-1], firms.assign(p_central=1.01), firms.assign(p_central=np.nan)]:
            with self.assertRaises(ValueError):
                fg.check_scores(a, x, scores, bad)

    def test_results_and_known_earnings_excluded_from_both_filing_sets(self):
        g, _, _, _, _, flags = fixture()
        flags.loc[0, "results"] = True
        flags.loc[1, "scheduled"] = True
        flags.loc[2, "overnight_specific"] = False
        d = fg.filings(g, flags)
        np.testing.assert_array_equal(d.iloc[:4], [[0, 0], [0, 0], [1, 0], [1, 1]])
        with self.assertRaises(ValueError):
            fg.filings(g, flags[:-1])

    def test_legacy_zero_day_reconciles_assignments(self):
        g, x, *_ = fixture()

        def archived(_path, columns):
            d = g.copy()
            d[fg.DAY] = d[fg.DAY].astype(str)
            d["variant_id"] = "canonical"
            d["wlite_selected_assignment_count"] = [3] * 4 + [0] * 4
            d["wlite_observed_no_selected_article"] = [0] * 4 + [1] * 4
            for col in columns:
                if col not in d:
                    d[col] = [.25] * 4 + [np.nan] * 4
            return d

        with patch.object(fg.pd, "read_parquet", side_effect=archived):
            d = fg.legacy_w17(g, x)
            self.assertEqual(d.shape, (8, 12))
            self.assertTrue(d.iloc[4:, 2:].eq(0).all().all())
            with self.assertRaises(AssertionError):
                fg.legacy_w17(g, x.iloc[:-1])


if __name__ == "__main__":
    unittest.main()
