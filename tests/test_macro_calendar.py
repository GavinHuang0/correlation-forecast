import unittest
from scripts import macro_calendar as cal, macro_calendar_verify as check


class CalendarTests(unittest.TestCase):
    def test_units(self):
        self.assertEqual(cal.value("-105K","nfp"),-105.)
        self.assertEqual(cal.value("0.1%","cpi"),.1)
        self.assertEqual(cal.value("<0.25%","fed"),.25)
        self.assertIsNone(cal.value("","ppi"))
        for label,kind in [("0.3%","nfp"),("20K","unemployment"),("0.5","cpi")]:
            with self.assertRaises(ValueError):
                cal.value(label,kind)

    def test_fields(self):
        record=cal.row("forex","2025-12-16","13:30","Non-Farm Employment Change",
                       "nfp",["64K","51K","-105K"],"142576")
        self.assertEqual(record["actual"],64.)
        self.assertEqual(record["forecast"],51.)
        self.assertEqual(record["previous"],-105.)

    def test_fraction(self):
        self.assertEqual(check.rate("1/4"),.25)
        self.assertEqual(check.rate("5-3/4"),5.75)

    def test_statement(self):
        html="February 01, 2023 <p>For release at 2:00 p.m. EST</p> The target range for the federal funds rate to 4&#8209;1/2 to 4-3/4 percent"
        self.assertEqual(check.parse(html,"2023-02-01"),4.75)
        for wrong in [html.replace("2023","2022"),html.replace("2:00","3:30"),html.replace("4-3/4","6")]:
            with self.assertRaises(ValueError):
                check.parse(wrong,"2023-02-01")


if __name__=="__main__":
    unittest.main()
