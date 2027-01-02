"""Text-free tests for the 5B article benchmark audit."""
import hashlib
import unittest

from scripts.news5_labels import cluster,evidence_stats,unique,features,ALIGNMENT


class LabelAudit(unittest.TestCase):
    def test_duplicate_keys(self):
        with self.assertRaises(ValueError):
            unique([dict(article_id="k"),dict(article_id="k")])

    def test_related_story_cluster_uses_transitive_links(self):
        groups=cluster(["airline cancels flights","airline cancels flights",
                        "factory strike","other unrelated report"],
                       ["flight restrictions","union demands jobs","union demands jobs","vessel movements"],
                       ["2026-04-01","2026-04-08","2026-05-01","2026-05-02"])
        self.assertEqual(groups[0],groups[2])
        self.assertNotEqual(groups[2],groups[3])

    def test_evidence_grounding(self):
        evidence="union demands jobs"
        digest=hashlib.sha256(evidence.encode()).hexdigest()
        value=evidence_stats(evidence,"jobs affected","A union demands jobs now",digest)
        self.assertFalse(value["exact"])
        self.assertAlmostEqual(value["token_recall"],1/3)
        with self.assertRaises(ValueError):
            evidence_stats(evidence,"jobs affected","Missing quote",digest)
        with self.assertRaises(ValueError):
            evidence_stats(evidence,"jobs affected","A union demands jobs now",None)
        self.assertFalse(evidence_stats("","jobs affected","",None)["exact"])

    def test_directional_alignment(self):
        self.assertEqual(ALIGNMENT["unclear"],{"unclear"})
        for k in ("mixed","common"):
            self.assertNotIn("single_firm_only",ALIGNMENT[k])
        self.assertIn("opposite_direction",ALIGNMENT["idiosyncratic"])

    def test_controls_use_metadata_only(self):
        raw=dict(source="publisher",vendor_tickers=["AAA","BBB","BBB"],
                 target={"ticker":"BBB","sector":"example","known_sector_peers":["AAA"]})
        amended=dict(raw,headline="some text",article_text="more evidence",
                     labels={},time_published_utc="2026-03-01")
        for arm in ("publisher","tags","combined"):
            self.assertEqual(features(raw,arm),features(amended,arm))
        self.assertEqual(features(raw,"publisher"),{"source":"publisher"})
        self.assertEqual(features(raw,"tags")["tagged"],1)
        self.assertEqual(features(raw,"tags")["peers"],1)


if __name__=="__main__":
    unittest.main()
