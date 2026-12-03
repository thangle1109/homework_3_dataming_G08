import unittest
import numpy as np
from sklearn.metrics import roc_auc_score
from run_followups import metrics,cluster_ci,view_text

class Tests(unittest.TestCase):
    def test_auc_ties(self):
        y=[1,0,1,0,1,0];s=[0.2,0.2,0.7,0.1,0.5,0.5]
        self.assertAlmostEqual(metrics(y,s)[0],roc_auc_score(y,s))
    def test_all_negative(self):
        self.assertTrue(np.isnan(metrics([0,0],[1,2])).all())
    def test_ndcg(self):
        m=metrics([1,0,0],[3,2,1]);self.assertAlmostEqual(m[2],1.0)
    def test_cluster_ci(self):
        a=np.array([[.9,.9,.9,.9],[.7,.7,.7,.7],[.8,.8,.8,.8]])
        b=a-.1
        r=cluster_ci(a,b,['U1','U1','U2'],20,42)
        self.assertEqual(r['users'],2)
        self.assertAlmostEqual(r['metrics']['AUC']['delta'],.1)
    def test_view(self):
        d={'title':'Team Wins','category':'sports','subcategory':'football'}
        self.assertEqual(view_text(d,'full'),'Team Wins category_sports subcategory_football')

if __name__=='__main__':unittest.main()
