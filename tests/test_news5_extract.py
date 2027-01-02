"""Label and timing checks on small inputs, independent of downloaded weights."""
import unittest
from pathlib import Path
import tempfile
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from scripts.news5_extract import concise,TASKS
from scripts.news5_score import (agreement,resample,partition,constrained,ALLOWED,S,D,features,logistic,
                                  read_scores,temp_weights,calibrated,vector_file)
from scripts.news5_stability import fit,predict


class TestNews5(unittest.TestCase):
    def test_group_visible_excerpt_only(self):
        row=dict(headline="Example",article_text="a"*512+"AFTER LIMIT",
                 target={"company":"Private name","ticker":"XYZ","known_sector_peers":["BBB"],"sector":"Energy"})
        prompt=concise(row,"group",False)
        self.assertNotIn("AFTER LIMIT",prompt)
        self.assertNotIn("Private name",prompt)
        self.assertIn("A. Operating",prompt)
        self.assertIn("D. Operating",concise(row,"group",True))
        self.assertIn("Private name",concise(row,S,False))

    def test_invalid_outputs_are_errors(self):
        y=np.array([0,0,2,2])
        p=np.array([0,-1,0,2])
        f1,accuracy=agreement(y,p,4,np.ones((1,len(y))))
        self.assertAlmostEqual(f1[0],f1_score(y,p,labels=[0,2],average="macro"))
        self.assertEqual(accuracy[0],.5)

    def test_resampling_keeps_dates_together(self):
        m=resample(pd.Series(["Mon","Tue","Mon","Wed"]),100)
        np.testing.assert_array_equal(m[:,0],m[:,2])
        np.testing.assert_array_equal(m[0],np.ones(4))
        np.testing.assert_array_equal(m[:,[0,1,3]].sum(1),np.full(101,3.))

    def test_enforces_label_protocol(self):
        scopes=np.repeat(np.eye(4),5,axis=0)*.97+.0075
        alignment=np.tile(np.eye(5),(4,1))*.95+.01
        a,b=constrained({S:scopes,D:alignment})
        self.assertTrue(ALLOWED[a,b].all())
        allowed=ALLOWED.ravel()
        np.testing.assert_array_equal(a[allowed],scopes.argmax(1)[allowed])
        np.testing.assert_array_equal(b[allowed],alignment.argmax(1)[allowed])

    def test_detects_temporal_overlap(self):
        dates=["2026-05-01"]*52+["2026-06-01"]*72
        s=["development"]*52+["evaluation"]*72
        meta=pd.DataFrame(dict(date=dates,split=s,chronological=s))
        a,b=partition(meta,"chronological")
        self.assertEqual((len(a),len(b)),(52,72))
        meta.loc[0,"date"]="2026-06-01"
        with self.assertRaises(ValueError): partition(meta,"chronological")

    def test_joint_classifier_handles_classes_absent_from_training(self):
        x=np.random.default_rng(8).normal(size=(36,6))
        labels={S:np.tile([0,1,2],12),D:np.tile([0,3,2],12),
                "event_family":np.tile([0,1,4],12),"information_status":np.tile([1,2,3],12)}
        tr,te=np.arange(27),np.arange(27,36)
        raw,joint=logistic(x,tr,te,labels,with_joint=True)
        self.assertTrue(ALLOWED[joint[S],joint[D]].all())
        for field in labels:
            self.assertTrue(np.isin(joint[field],labels[field][tr]).all())
            self.assertEqual(len(raw[field]),len(te))

    def test_missing_field_or_order(self):
        row=dict(field="group",article_id="a",labels=list(TASKS["group"]),tokens=[12,12],scores=[[.25]*4]*2)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"records"
            p.write_text(json.dumps(row),encoding="utf8")
            with self.assertRaises(ValueError): read_scores(p,["a"])
            row["scores"]=[[.25]*4]
            p.write_text(json.dumps(row),encoding="utf8")
            with self.assertRaises(ValueError): read_scores(p,["a"])
            f=Path(d)/"features.npz"
            np.savez(f,x=np.array([[1],[2]]),keys=["z","a"])
            self.assertEqual(vector_file(f,["a","z"])[0,0],2)
            with self.assertRaises(ValueError): vector_file(f,["a","b"])

    def test_training_features_ignore_test_distribution(self):
        x=np.random.default_rng(22).normal(size=(40,16)).astype(np.float32)
        y=np.tile(np.arange(4),10)
        tr=np.arange(30)
        for h in (False,True):
            changed=x.copy()
            changed[30:]+=40.
            np.testing.assert_array_equal(features(x,tr,h)[:30],features(changed,tr,h)[:30])
        ref=LogisticRegression(C=1.,class_weight="balanced",max_iter=1000)
        features0=features(x,tr,True)
        p=ref.fit(features0[tr],y[tr]).predict_proba(features0[30:])
        y[30:]=3
        head=fit(x,tr,y)
        np.testing.assert_allclose(p,predict(x[30:],head),atol=2e-6)

    def test_temperature_preserves_ranking(self):
        p=np.array([[.9,.05,.05],[.7,.1,.2]])
        t=calibrated(p,np.array([0,0]))
        q=temp_weights(p,t)
        np.testing.assert_allclose(q.sum(1),1)
        np.testing.assert_array_equal(q.argmax(1),p.argmax(1))


if __name__=="__main__":
    unittest.main()
