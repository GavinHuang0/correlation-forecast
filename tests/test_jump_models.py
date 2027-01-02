"""Checks on stale controls, training cutoffs, event timing and protected shifts."""
import unittest

import numpy as np
import pandas as pd

from scripts import jump_evidence as e, jump_models as m, jump_stocks as s


class JumpModelTests(unittest.TestCase):
    def test_strict_completed_labels(self):
        dates = pd.date_range("2023-12-28",periods=6)
        d = pd.DataFrame({m.DATE:dates,"end_date":dates+pd.Timedelta(days=2),"fold":[8]*4+[9]*2})
        train,test = m.split(d,9)
        self.assertEqual(train.tolist(),[True,True,False,False,False,False])
        self.assertEqual(test.tolist(),[False]*4+[True]*2)

    def test_train_only_scaling_inactive_features_and_clipping(self):
        a = pd.DataFrame(dict(x=[-1.,1.],flat=[0,0]))
        b = pd.DataFrame(dict(x=[2.,900.],flat=[1,20]))
        train,test = m.design(a,b,["x","flat"])
        np.testing.assert_array_equal(train,[[1,-1,0],[1,1,0]])
        np.testing.assert_array_equal(test,[[1,2,0],[1,4,0]])

    def test_no_events_and_constant_intercept(self):
        a = np.ones((20,1))
        np.testing.assert_allclose(m.logit(a,np.zeros(20),a),.5/21)
        np.testing.assert_allclose(m.logit(a,np.arange(20)<5,a),5.5/21)
        np.testing.assert_allclose(m.ridge(a,np.arange(20),a)[1],9.5)

    def test_no_target_or_future_schedule_in_core(self):
        for h in (1,5):
            for name,cols in m.features(h).items():
                self.assertEqual(len(cols),len(set(cols)))
                self.assertFalse({"change","actual","cross_actual","cross_change","end_date"} & set(cols))
                if name not in ("schedule","fed"):
                    self.assertFalse(any(c.startswith("sched_") for c in cols))
                if h==1:
                    self.assertFalse(any(c.endswith("next4") for c in cols))
        self.assertTrue(set(m.features(1)["control"])<set(m.features(1)["full"]))

    def test_past_only_alert_and_share(self):
        dates = pd.date_range("2024-01-01",periods=22)
        vals = np.zeros(22)
        vals[-2:] = [2.,100.]
        d = pd.DataFrame({m.DATE:dates,"n_count":30,"spy_overnight":vals,"resp_spy":0.,
                          "resp_abs_spy":0.})
        daily = d[[m.DATE,"n_count"]].copy()
        for col in m.TOPICS:
            daily[col] = [0]*20+[3,30]
        result = m.add_relative(d,daily)
        self.assertTrue(result.warn_joint.iloc[20])
        self.assertAlmostEqual(result.diff_stress.iloc[20],3/32)
        self.assertAlmostEqual(result.diff_title.iloc[21],(30-3/20)/32)
        self.assertFalse(result.warn_gap.iloc[:20].any())

    def test_episode_merging_and_disjoint_offsets(self):
        d = pd.DataFrame(dict(session=[0,1,2,5,10,12],jump_event=[1,1,0,1,1,1]))
        self.assertEqual(e.episode_ids(d,1).tolist(),[1,1,2,3,4])
        self.assertEqual(e.episode_ids(d,5).tolist(),[1,1,1,2,2])
        d["fold"] = 9
        d[m.DATE] = pd.Timestamp("2024-01-02")+pd.to_timedelta(d.session,unit="D")
        d["end_date"] = d[m.DATE]+pd.Timedelta(days=4)
        phase = [v for k,v in e.samples(d,5).items() if k.startswith("phase_")]
        np.testing.assert_array_equal(sum(phase),np.ones(len(d)))
        for mask in phase:
            self.assertTrue((d.session[mask].diff().dropna()>=5).all())

    def test_alert_denominators(self):
        stats = e.alerts(pd.Series([1,1,1,0,0]),[True,False,False,True,False])
        self.assertEqual((stats["hits"],stats["misses"],stats["false_alarms"]),(1,2,1))
        self.assertEqual(stats["precision"],.5)
        self.assertEqual(stats["capture"],1/3)
        self.assertTrue(np.isnan(e.alerts(np.zeros(5),np.zeros(5))["precision"]))

    def test_protection(self):
        d = pd.DataFrame({m.DATE:[1,1,2,2],"reference":[.2,.1,.5,.4],"extended":[1,0,0,1]})
        d.extended = d.extended.astype(bool)
        moves = pd.DataFrame({m.DATE:[1,2],**{k:[.3,-.7] for k in s.MODELS}})
        p = s.apply_protected(d,moves)
        for name in s.MODELS:
            np.testing.assert_allclose(p[name],[.2,.4,-.2,.4])

    def test_test_labels_do_not_enter_adjustments(self):
        fields = set(sum(m.features(1).values(),[])+s.CHECK["old_pre"])
        rng = np.random.default_rng(51)
        d = pd.DataFrame({k:rng.normal(size=30) for k in sorted(fields)})
        d[m.DATE] = pd.date_range("2024-06-11",periods=30)
        d["end_date"] = d[m.DATE]
        d["session"] = np.arange(len(d))
        d["fold"] = [9]*20+[10]*10
        d["jump_event"] = 0
        d["residual"] = rng.normal(size=30)
        d["warn_gap"] = d["warn_joint"] = d["sched_fed"] = True
        d["alert_price"],d["alert_full"] = False, True
        before = s.shifts(d,1)
        self.assertTrue(before.gate_price_macro.eq(0).all())
        np.testing.assert_array_equal(before.gate_full_news,before.add_news)
        d.loc[d.fold.eq(10),"residual"] = 900
        after = s.shifts(d,1)
        pd.testing.assert_frame_equal(before,after)
        self.assertAlmostEqual(before.on_joint.iloc[0],max(0,d.residual.iloc[:20].sum()/40))


if __name__=="__main__":
    unittest.main()
