import unittest

import numpy as np
import pandas as pd

from scripts import news5h_breadth as b


def panel():
    return pd.DataFrame([(day, sector, symbol) for day in (1, 2)
                         for sector, stocks in (("x", "ABC"), ("y", "DEF"))
                         for symbol in stocks], columns=b.KEY)


def linked(*stories):
    return pd.DataFrame([(day, "x" if symbol in "ABC" else "y", symbol, article)
                         for day, article, stocks in stories for symbol in stocks], columns=b.KEY + [b.ID])


class Breadth(unittest.TestCase):
    def test_uncovered_rows_and_no_news_mornings(self):
        grid = panel()
        self.assertTrue(b.breadth(grid, linked()).eq(0).all().all())
        out = b.breadth(grid, linked((1, "a", "A")))
        np.testing.assert_allclose(out.iloc[0], [1 / 6, .5, 0, 0, 1, 0, 0])
        np.testing.assert_allclose(out.iloc[1], [1 / 6, .5, 0, .5, 0, 0, 0])
        self.assertTrue(out.iloc[6:].eq(0).all().all())

    def test_shared_stories_do_not_count_as_independent(self):
        grid = panel()
        links = linked((1, "a", "AB"), (1, "b", "AB"), (1, "c", "C"))
        out = b.breadth(grid, links)
        np.testing.assert_allclose(out.iloc[0], [.5, .5, 0, 1, 0, .5, .5])
        np.testing.assert_allclose(out.iloc[2], [.5, .5, 0, 1, 1, 0, 1])
        extra = pd.concat([links, linked((1, "d", "A"))], ignore_index=True)
        # A has a target-only story, but B has no story omitting A.
        self.assertEqual(b.breadth(grid, extra).separate.iat[0], .5)
        both = pd.concat([extra, linked((1, "e", "B"))], ignore_index=True)
        self.assertEqual(b.breadth(grid, both).separate.iat[0], 1.)

    def test_distinct_firms_sectors_and_cross_industry_membership(self):
        links = linked((1, "a", "ABD"), (1, "b", "AD"), (1, "c", "A"))
        links["weight"] = [.4, .5, .6, .1, .8, .7]
        out = b.breadth(panel(), links)
        np.testing.assert_allclose(out.iloc[0], [2/6, .75, .3, .25, .7, .1, 0])
        np.testing.assert_allclose(out.iloc[3], [2/6, .75, .3, 0, 0, 0, 0])
        # Repeated cross-sector mention takes the maximum joint weight, not max(A)*max(D).
        self.assertAlmostEqual(out.across.iat[0], .5 * .6)

    def test_event_overlap_excludes_other_and_preserves_prior_weight(self):
        links = linked((1, "a", "A"), (1, "b", "B"), (1, "c", "C"))
        links["weight"] = [.8, .75, .4]
        links[b.EVENT + ["event_X"]] = np.array([[.6,.2,.1,.1], [.3,.4,.1,.2], [0,0,0,1]])
        out = b.breadth(panel(), links)
        score = .8 * .75 * (.6*.3 + .2*.4 + .1*.1)
        np.testing.assert_allclose(out.separate[:3], [score/2, score/2, 0])
        np.testing.assert_allclose(out.peers[:3], [(.75+.4)/2, (.8+.4)/2, (.8+.75)/2])

    def test_different_mornings_cannot_interact(self):
        grid = panel().sample(frac=1, random_state=4)
        links = linked((1, "same", "AB"), (2, "same", "CD"), (2, "next", "A"))
        out = b.breadth(grid, links)
        self.assertTrue(out.index.equals(grid.index))
        earlier = grid.forecast_date.eq(1)
        pd.testing.assert_frame_equal(out[earlier], b.breadth(grid[earlier], links[links.forecast_date == 1]))
        pd.testing.assert_frame_equal(out, b.breadth(grid, links.iloc[::-1]))
        self.assertTrue(out.loc[earlier, "across"].eq(0).all())

    def test_invalid_input_rejected(self):
        grid = panel()
        links = linked((1, "a", "AB"))
        for bad in [links.assign(stock="B"), links.assign(sector="y"), links.assign(weight=np.nan),
                    links.assign(weight=1.01), links.assign(event_P=.4),
                    links.assign(event_O=1., event_P=.4, event_M=0.),
                    links.assign(event_O=[.1,.2], event_P=.4, event_M=.2)]:
            with self.assertRaises(ValueError):
                b.breadth(grid, bad)
        with self.assertRaises(ValueError):
            b.breadth(grid[grid.stock != "B"], links)


if __name__ == "__main__":
    unittest.main()
