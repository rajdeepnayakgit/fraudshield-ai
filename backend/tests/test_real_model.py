"""Tests against the checked-in ULB model, not fabricated model results."""
import math, unittest
from pathlib import Path
import numpy as np
from fraudshield.real_model import RealDetector, transform, RAW_FEATURES, FEATURES

class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=RealDetector(Path(__file__).resolve().parents[1]/'artifacts')
        cls.m=cls.d.metrics

    def test_verified_dataset_and_time_disjoint_partitions(self):
        d=self.m['dataset'];s=self.m['splits']
        self.assertEqual(d['total_rows'],284807)
        self.assertEqual(d['frauds'],492)
        self.assertEqual(d['source_sha256'],'76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89')
        self.assertEqual(sum(x['rows'] for x in s.values()),d['total_rows'])
        self.assertEqual(sum(x['frauds'] for x in s.values()),d['frauds'])
        self.assertLess(s['train']['time_end'],s['validation']['time_start'])
        self.assertLess(s['validation']['time_end'],s['test']['time_start'])

    def test_winner_and_error_metrics_consistent(self):
        models=self.m['models']
        self.assertEqual(set(models),{'logistic_regression','random_forest','xgboost'})
        self.assertEqual(self.m['winner'],max(models,key=lambda name:models[name]['validation']['pr_auc']))
        w=models[self.m['winner']]
        self.assertEqual(self.d.threshold,w['threshold'])
        for model in models.values():
            for partition in ('validation','test'):
                t=model[partition]; c=t['confusion']; tn,fp,fn,tp=[c[k] for k in ('tn','fp','fn','tp')]
                self.assertEqual(tn+fp+fn+tp,self.m['splits'][partition]['rows'])
                self.assertEqual(fn+tp,self.m['splits'][partition]['frauds'])
                self.assertAlmostEqual(t['precision'],tp/(tp+fp))
                self.assertAlmostEqual(t['recall'],tp/(tp+fn))
                self.assertAlmostEqual(t['f1'],2*tp/(2*tp+fp+fn))

    def test_replay_chronological_subset_and_labels(self):
        rows=self.d.replay
        self.assertLess(len(rows),self.m['splits']['test']['rows'])
        self.assertEqual(len(rows),self.m['replay']['rows'])
        self.assertEqual(sum(r['actual'] for r in rows),self.m['replay']['frauds'])
        self.assertEqual(sum(r['sample_kind']=='systematic' for r in rows),740)
        self.assertTrue(self.m['replay']['note'])
        self.assertEqual(sorted(r['source_index'] for r in rows),[r['source_index'] for r in rows])
        self.assertTrue(all(self.m['splits']['test']['time_start']<=r['time']<=self.m['splits']['test']['time_end'] for r in rows))
        self.assertEqual(len(set(r['source_index'] for r in rows)),len(rows))
        self.assertTrue(all(set(r['features'])==set(RAW_FEATURES) and r['actual'] in (0,1) for r in rows))

    def test_real_xgb_tree_shap_additivity_and_decisions(self):
        records=[self.d.replay[0],next(r for r in self.d.replay if r['actual']==1),self.d.replay[-1]]
        for r in records:
            pred=self.d.predict(r['features'])
            self.assertEqual(pred['alert'],pred['score']>=self.d.threshold)
            self.assertTrue(math.isfinite(pred['inference_ms']) and pred['inference_ms']>=0)
            self.assertEqual(len(pred['explanations']),4)
            margin=pred['shap_base_value']+sum(e['contribution'] for e in pred['explanations'])+pred['shap_other_contribution']
            score=1/(1+math.exp(-margin))
            self.assertAlmostEqual(score,pred['score'],places=5)

    def test_deployed_model_matches_offline_error_prediction(self):
        # Every heldout positive is included in replay, so at least one heldout
        # false-negative audit example has an exact matching historical row.
        errors=[x for x in self.m['error_analysis']['examples'] if x['kind']=='false_negative']
        records={r['source_index']:r for r in self.d.replay}
        for err in errors[:3]:
            pred=self.d.predict(records[err['source_index']]['features'])
            self.assertAlmostEqual(pred['score'],err['score'],places=6)
            self.assertEqual(pred['alert'],bool(err['prediction']))

    def test_fixed_psi_reference_bins(self):
        reference=self.m['reference']
        self.assertEqual(set(reference['bins']),set(FEATURES+['prediction_score']))
        for key,edges in reference['bins'].items():
            p=reference['distributions'][key]
            self.assertEqual(len(edges)+1,len(p))
            self.assertEqual(sorted(set(edges)),edges)
            self.assertTrue(all(math.isfinite(x) for x in edges))
            self.assertTrue(all(0<=x<=1 for x in p))
            self.assertAlmostEqual(sum(p),1)

    def test_invalid_features_rejected(self):
        raw=dict(self.d.replay[0]['features'])
        self.assertEqual(set(transform(raw)),set(FEATURES))
        for invalid in ({},dict(raw,Amount=-1),dict(raw,V1=float('nan')),dict(raw,Time=float('inf')),dict(raw,V2=True)):
            with self.assertRaises(ValueError):self.d.predict(invalid)
