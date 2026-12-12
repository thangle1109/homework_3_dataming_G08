import unittest
import csv
import tempfile
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.metrics import roc_auc_score
from run_followups import (metrics,cluster_ci,view_text,load_behaviors,popularity_counts,
    sparse_scores,top_five_quality,uncertainty_summary,load_external_scores,topic_overlap_diagnostics)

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

    def test_training_keeps_single_class_histories_and_exposures(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'behaviors.tsv'
            with path.open('w',newline='') as stream:
                csv.writer(stream,delimiter='\t').writerows([
                    ['1','U1','11/01/2019 01:00:00 AM','N1','N2-1'],
                    ['2','U2','11/01/2019 02:00:00 AM','N3','N2-0'],
                    ['3','U1','11/01/2019 03:00:00 AM','','N1-1 N3-0']])
            self.assertEqual(len(load_behaviors(path)),1)
            train=load_behaviors(path,require_mixed_labels=False)
            self.assertEqual(len(train),3)
            self.assertEqual(popularity_counts(train),{'N1':2,'N2':1,'N3':1})

    def test_candidate_and_history_metadata_can_be_masked_independently(self):
        row={'history':['H'],'candidates':[('A',1),('B',0)]}
        lookup={'H':0,'A':1,'B':2}
        full=sparse.csr_matrix([[1.,1.],[1.,0.],[0.,1.]])
        title=sparse.csr_matrix([[1.,0.],[1.,0.],[0.,0.]])
        np.testing.assert_equal(sparse_scores(row,full,lookup),[1.,1.])
        np.testing.assert_equal(sparse_scores(row,full,lookup,title),[1.,0.])
        np.testing.assert_equal(sparse_scores(row,title,lookup,full),[1.,0.])
        empty={**row,'history':[]}
        np.testing.assert_equal(sparse_scores(empty,full,lookup),[0.,0.])

    def test_shared_bootstrap_outputs_all_pairs_and_larger_resample_diagnostic(self):
        a=np.asarray([[.8]*4,[.6]*4,[.9]*4])
        intervals,pairs,stability=uncertainty_summary(
            {'MostPop':a-.2,'subcategory_only':a-.1,'full':a},['U1','U1','U2'],20,42,
            stability_bootstrap=40)
        self.assertEqual(len(pairs),3)
        self.assertEqual(set(intervals),{'MostPop','subcategory_only','full'})
        self.assertEqual(stability['status'],'completed')
        self.assertAlmostEqual(pairs['full_minus_MostPop']['metrics']['nDCG@5']['delta'],.2)
        np.testing.assert_allclose(pairs['full_minus_subcategory_only']['metrics']['AUC']['95CI'],[.1,.1])
        self.assertFalse(stability['comparisons']['full_minus_MostPop']['AUC']['zero_inclusion_changed'])

    def test_feed_proxies_handle_unknown_categories_and_empty_history(self):
        news={'H':{'category':'sports'},'A':{'category':'sports'},'B':{'category':'finance'}}
        row={'history':['H'],'candidates':[('A',1),('B',0),('UNKNOWN',0)]}
        np.testing.assert_equal(top_five_quality(row,[3,2,1],news),[1.,.5])
        self.assertTrue(np.isnan(top_five_quality({**row,'history':[]},[3,2,1],news)[1]))
        overlap=topic_overlap_diagnostics([row],news)
        self.assertEqual(overlap['category']['mean_within_impression_overlap_auc'],1.)

    def test_external_scores_require_complete_finite_unique_coverage(self):
        rows={'validation':[{'id':'1','candidates':[('A',1),('B',0)]}],
              'test':[{'id':'2','candidates':[('A',0),('B',1)]}]}
        records=[[split,row['id'],nid,'Neural',float(label)] for split,values in rows.items()
                 for row in values for nid,label in row['candidates']]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'scores.csv'
            def write(data):
                with path.open('w',newline='') as stream:
                    writer=csv.writer(stream);writer.writerow(['split','impression_id','news_id','model','score']);writer.writerows(data)
            write(records)
            self.assertEqual(len(load_external_scores([path],rows)['Neural']),4)
            write(records[:-1])
            with self.assertRaisesRegex(ValueError,'missing'):load_external_scores([path],rows)
            write(records+[records[0]])
            with self.assertRaisesRegex(ValueError,'duplicate'):load_external_scores([path],rows)
            write([records[0][:-1]+['nan']]+records[1:])
            with self.assertRaisesRegex(ValueError,'nonfinite'):load_external_scores([path],rows)
            write([['test','unknown','A','Neural',.5]]+records[1:])
            with self.assertRaisesRegex(ValueError,'unexpected'):load_external_scores([path],rows)

if __name__=='__main__':unittest.main()
