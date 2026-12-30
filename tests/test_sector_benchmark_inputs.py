import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scripts import sector_benchmark_inputs as inputs


class SectorBenchmarkInputsTests(unittest.TestCase):
    def test_overlap_must_match_every_saved_pair_and_score(self):
        rows = pd.DataFrame({"forecast_date": pd.to_datetime(["2026-07-31", "2026-08-03", "2026-08-04"]),
                             "long": ["X", "Y", "Z"], "short": ["Z", "X", "Y"], "score": [1., 2., 3.]})
        saved = rows.iloc[1:].reset_index(drop=True)
        actual = inputs._overlap(rows, saved, "2026-08-03")
        pd.testing.assert_frame_equal(saved, actual)
        for changed in (rows.iloc[:-1], rows.assign(long="Y"), rows.assign(score=rows.score + 1e-7)):
            with self.assertRaises(AssertionError):
                inputs._overlap(changed, saved, "2026-08-03")

    def test_continuous_calendar_includes_july_and_requires_prior_information(self):
        sessions = pd.bdate_range("2026-06-30", "2026-08-14")
        test = {"start": "2026-08-03", "end": "2026-08-14", "sessions": 10, "fold": "fold_14"}
        frame = pd.DataFrame({"forecast_date": sessions[1:-4], "asof_session": sessions[:-5]})
        frame = frame.merge(pd.DataFrame({"stock": list(range(50))}), how="cross")
        calendar = inputs._dates(frame, sessions, test)
        self.assertTrue(calendar.fold.eq("fold_14").all())
        self.assertEqual(list(calendar.trade_date), list(sessions[1:]))
        for bad in (frame.iloc[1:], frame.assign(asof_session=frame.forecast_date)):
            with self.assertRaises(ValueError):
                inputs._dates(bad, sessions, test)

    def test_incomplete_or_altered_cache_cannot_be_loaded(self):
        with tempfile.TemporaryDirectory() as root, patch.object(inputs, "SOURCE", Path(root)):
            studies = ["expanded", "new_only"]
            hashes = {}
            for key in inputs._cache_keys(studies):
                path = Path(root) / key
                path.write_bytes(b"frozen")
                hashes[key] = inputs.sha256_file(path)
            audit = {"v10_manifest": inputs.MANIFEST_SHA256,
                     "builder_sha256": inputs.sha256_file(Path(inputs.__file__)), "sha256": hashes}
            inputs._verify_cache(audit, studies)
            with self.assertRaises(ValueError):
                inputs._verify_cache({**audit, "sha256": {}}, studies)
            (Path(root) / "expanded_july.parquet").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                inputs._verify_cache(audit, studies)

    @unittest.skipUnless((inputs.SOURCE / "audit.json").exists(), "Requires the local July cache")
    def test_prior_portfolio_is_authoritative_after_warmup(self):
        panel, paths, _, _, calendar, books, audit = inputs.load_v10()
        self.assertEqual(len(calendar), 125)
        self.assertEqual(len(panel), 121 * 50)
        self.assertEqual(len(paths), 5 * len(panel))
        self.assertEqual(audit["warmup_sessions"], 22)
        self.assertEqual(audit["replayed_forecasts"], 4950)
        for study, (pairs, saved) in books.items():
            self.assertEqual(len(pairs), 121 * 5 * 2)
            self.assertEqual(len(saved), 103 * 2)
            self.assertTrue(saved.variant.eq("net").all())
            self.assertEqual(set(saved.model), {"A", "B"})
            self.assertTrue(saved.trade_date.ge("2026-08-03").all())
            archived = pd.read_parquet(inputs.v10.OUT / study / "candidates.parquet")
            pd.testing.assert_frame_equal(pairs[pairs.forecast_date.ge("2026-08-03")].reset_index(drop=True),
                                          archived.reset_index(drop=True), check_exact=True)


if __name__ == "__main__":
    unittest.main()
