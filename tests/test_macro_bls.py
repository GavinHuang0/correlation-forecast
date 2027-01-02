"""Calendar alignment and first-print checks for the dated BLS archive."""
import unittest
import pandas as pd
from scripts import macro_bls as b


class OfficialFirstPrints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(b.INPUT)
        cls.calendar = pd.read_csv(b.CALENDAR)
        cls.monthly,cls.annual = b.build(cls.data,cls.calendar)

    def test_release_coverage(self):
        self.assertEqual(len(self.monthly),316)
        self.assertEqual(len(self.annual),212)
        self.assertEqual(self.monthly.release_time_et.unique().tolist(),["08:30"])
        self.assertEqual(self.monthly.indicator.nunique(),6)
        self.assertFalse(self.monthly.duplicated(["indicator","period"]).any())

    def test_shutdown(self):
        self.assertFalse(self.monthly.period.eq("2025-10").any())
        self.assertFalse(self.monthly.release_date.eq("2025-12-18").any())
        self.assertEqual(self.annual.query('release_date=="2025-12-18"').actual.tolist(),[2.7,2.6])
        self.assertEqual(self.monthly.query('release_date=="2025-12-16"').actual.tolist(),[64.,4.6])
        self.assertEqual(self.monthly.query('release_date=="2025-11-20"').period.unique().tolist(),["2025-09"])

    def test_signed_values(self):
        self.assertEqual(self.monthly.query('release_date=="2026-03-06"').actual.tolist(),[-92.,4.4])
        self.assertEqual(self.monthly.query('release_date=="2024-07-11"').actual.tolist(),[-.1,.1])
        self.assertEqual(self.monthly.query('release_date=="2025-01-14"').actual.tolist(),[.2,0.])

    def test_duplicates_and_wrong_date(self):
        for key,value in [("release_time_et","10:00"),("release_date","2026-01-02"),
                          ("period","2026-01"),("release_id",self.data.release_id.iat[1])]:
            d = self.data.copy()
            d.loc[0,key] = value
            with self.assertRaises(ValueError):
                b.build(d,self.calendar)

    def test_false_cpi_reconstruction(self):
        d = self.data.copy()
        d.loc[d.release_date.eq("2025-12-18"),"headline"] = .2
        with self.assertRaises(ValueError):
            b.build(d,self.calendar)

    def test_crosscheck(self):
        checks = pd.read_csv(b.VALIDATION)
        self.assertEqual(sum(b.verify(self.monthly,checks).values()),316)
        checks.loc[0,"verified_value"] += 1.
        with self.assertRaises(ValueError):
            b.verify(self.monthly,checks)


if __name__=="__main__":
    unittest.main()
