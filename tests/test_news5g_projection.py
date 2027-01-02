import unittest

import numpy as np
import pandas as pd

from scripts import news5g_prepare as prepare, news5g_probabilities as project


class ProjectionTests(unittest.TestCase):
    def test_training_overlap_uses_context_and_not_evaluation(self):
        part=pd.DataFrame({"uid":[f"d{i}" for i in range(160)]+["other"],
                           "split":["development"]*160+["evaluation"],"context_id":["prior"]+[""]*160})
        source=pd.DataFrame({"uid":[*part.uid,"prior"],"provider_article_id":[*part.uid,"prior"]})
        source["canon"]="title "+source.uid
        source["normalized_title_cluster_id"]="cluster "+source.uid
        source["excerpt"]="long "*16+source.uid
        a=pd.DataFrame({"article_id":["d0","next","other","abc","def","ghi"],
                        "extract_id":["a","b","c","d","e","f"],
                        "headline":["unrelated","Title: PRIOR","title other","x","y","z"],
                        "description":["","","long "*16+"other","","long "*16+"d3","long"],
                        "normalized_title_cluster_id":["x","y","cluster other","cluster d2","w","z"]})
        self.assertEqual(list(prepare.overlap(a,source,part).extract_id),list("abde"))

    def test_hybrid_event_and_mean_status(self):
        def sample(p):
            d={"extract_id":["a"]}
            for field in project.TASKS["article"]:
                d.update({name:[p if i==0 else 1-p if i==1 else 0]
                          for i,name in enumerate(project.columns(field))})
            return pd.DataFrame(d)
        result=project.blend(sample(.1),sample(.9),"article")
        self.assertAlmostEqual(result.event_O.iat[0],.1)
        self.assertAlmostEqual(result.scope_F.iat[0],.5)
        self.assertAlmostEqual(result.status_F.iat[0],.5)

    def test_firm_alignment_and_average(self):
        a=pd.DataFrame({"extract_id":["a_1"],"stock":["AMD"],"p_central":[.9]})
        b=a.assign(p_central=.3)
        self.assertAlmostEqual(project.blend(a,b,"firm").p_central.iat[0],.6)
        with self.assertRaises(AssertionError):
            project.blend(a,b.assign(stock="CVX"),"firm")

    def test_bad_probabilities(self):
        for bad in [[[1.,.1]],[[1.1,-.1]],[[np.nan,.3]]]:
            with self.assertRaises((ValueError,AssertionError)):
                project.validate(np.array(bad))


if __name__=="__main__":
    unittest.main()
