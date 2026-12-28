import tempfile, unittest, os, math
from unittest.mock import patch
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient
from fraudshield.api import create_app, Limit
from fraudshield.store import Store
from fraudshield.model import Detector, synthetic, FEATURES
class System(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector=Detector()
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.store=Store(os.getenv('TEST_DATABASE_URL') or 'sqlite:///'+self.tmp.name+'/test.db')
        self.client=TestClient(create_app(self.store,self.detector));self.client.__enter__()
        self.a={'X-Demo-Session':'a'*32};self.b={'X-Demo-Session':'b'*32}
        self.client.delete('/api/transactions',headers=self.a);self.client.delete('/api/transactions',headers=self.b)
    def tearDown(self):
        self.client.delete('/api/transactions',headers=self.a);self.client.delete('/api/transactions',headers=self.b)
        self.client.__exit__(None,None,None);self.tmp.cleanup()
    def test_real_model_holdout(self):
        m=self.detector.metrics
        self.assertEqual(m['train']+m['validation']+m['test'],24000)
        self.assertEqual(sum(m['xgboost']['confusion'].values()),m['test'])
        self.assertGreater(m['xgboost']['roc_auc'],.7)
        self.assertGreater(m['xgboost']['pr_auc'],m['prevalence'])
    def test_contributions_match_raw_margin(self):
        from xgboost import DMatrix
        x,_=synthetic(12)
        booster=self.detector.model.get_booster(); dm=DMatrix(x)
        c=booster.predict(dm,pred_contribs=True); marg=booster.predict(dm,output_margin=True)
        np.testing.assert_allclose(c.sum(axis=1),marg,rtol=1e-4,atol=1e-4)
    def test_prediction_and_persistence(self):
        r=self.client.post('/api/simulate',headers=self.a,json={'count':4,'scenario':'mixed'})
        self.assertEqual(r.status_code,200,r.text); rows=r.json();self.assertEqual(len(rows),4)
        for row in rows:
            self.assertTrue(0<=row['score']<=1);self.assertEqual(len(row['explanations']),4);self.assertEqual(set(row['features']),set(FEATURES))
            self.assertEqual(row['alert'],row['score']>=self.detector.metrics['threshold'])
        self.assertEqual({r['id'] for r in rows},{r['id'] for r in self.client.get('/api/transactions',headers=self.a).json()})
        self.assertEqual(len(self.store.rows('a'*32)),4)
        self.assertEqual(self.client.get('/api/transactions',headers=self.b).json(),[])
    def test_batch_chronological_order(self):
        generated=[]
        for _ in range(2):
            result=self.client.post('/api/simulate',headers=self.a,json={'count':8,'scenario':'stress'})
            self.assertEqual(result.status_code,200,result.text)
            generated.extend(result.json())
        rows=self.client.get('/api/transactions',headers=self.a).json()
        expected=sorted(generated,key=lambda row: datetime.fromisoformat(row['timestamp']),reverse=True)
        self.assertEqual([r['id'] for r in rows],[r['id'] for r in expected])
        self.assertEqual(next((r['id'] for r in rows if r['alert']),None),next((r['id'] for r in expected if r['alert']),None))
    def test_same_storage_timestamp_and_ledger_cap(self):
        # Random IDs intentionally oppose chronological order; existing DBs have equal created values.
        now=datetime.now(timezone.utc)
        records=[{'id':f'TX-order-{500-i:04d}','timestamp':(now+timedelta(microseconds=i)).isoformat(),'alert':True} for i in range(501)]
        self.store.add('a'*32,records)
        rows=self.client.get('/api/transactions',headers=self.a).json()
        self.assertEqual([r['id'] for r in rows],[r['id'] for r in reversed(records[1:])])
    def test_clear_scoped(self):
        for h in [self.a,self.b]:
            self.assertEqual(self.client.post('/api/simulate',headers=h,json={'count':1}).status_code,200)
        self.assertEqual(self.client.delete('/api/transactions',headers=self.a).status_code,200)
        self.assertEqual(len(self.store.rows('a'*32)),0);self.assertEqual(len(self.store.rows('b'*32)),1)
    def test_validation(self):
        for body in ({'count':0},{'count':13},{'count':'2'},{'scenario':'unknown'},{'card_number':'not-real'},{'count':True}):
            self.assertEqual(self.client.post('/api/simulate',headers=self.a,json=body).status_code,422)
    def test_no_validation_echo(self):
        r=self.client.post('/api/simulate',headers=self.a,json={'unknown':'sensitive-fake-value'})
        self.assertEqual(r.status_code,422);self.assertNotIn('sensitive-fake-value',r.text)
    def test_session_token(self):
        self.assertEqual(self.client.get('/api/transactions',headers={'X-Demo-Session':"a' OR 1=1 --"}).status_code,400)
        self.assertEqual(self.client.get('/api/transactions').status_code,422)
    def test_origin_and_size(self):
        blocked=self.client.post('/api/simulate',headers={**self.a,'Origin':'https://untrusted.invalid'},json={})
        self.assertEqual(blocked.status_code,403);self.assertEqual(blocked.headers['x-content-type-options'],'nosniff')
        self.assertEqual(self.client.post('/api/simulate',headers={**self.a,'Origin':'http://[invalid'},json={}).status_code,403)
        self.assertEqual(self.client.post('/api/simulate',headers=self.a,content='x').status_code,415)
        self.assertEqual(self.client.post('/api/simulate',headers={**self.a,'Content-Type':'application/json'},content='x'*4097).status_code,413)
    def test_health_checks_real_database_and_recovers(self):
        self.assertTrue(self.store.ping())
        with patch.object(self.store,'ping',side_effect=RuntimeError('private-connection-string')):
            r=self.client.get('/api/health')
            self.assertEqual(r.status_code,503)
            self.assertEqual(r.json()['status'],'unavailable')
            self.assertNotIn('private-connection-string',r.text)
            self.assertEqual(r.headers['cache-control'],'no-store')
        r=self.client.get('/api/health')
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()['status'],'ready')
        self.assertEqual(r.json()['version'],'1.1.0')
    def test_lazy_schema_startup_recovers_after_failed_connection(self):
        local=Store('sqlite:///'+self.tmp.name+'/lazy.db')
        with patch('fraudshield.store.sqlite3.connect',side_effect=OSError('temporary outage')):
            with TestClient(create_app(local,self.detector)) as client:
                self.assertEqual(client.get('/api/health').status_code,503)
        with TestClient(create_app(local,self.detector)) as client:
            self.assertEqual(client.get('/api/health').status_code,200)
            self.assertEqual(client.get('/api/transactions',headers=self.a).json(),[])
    def test_score_precision_preserves_threshold_decision(self):
        cutoff=self.detector.metrics['threshold']
        features=synthetic(1)[0].iloc[0].to_dict()
        for exact,flag in [(cutoff-0.00000001,False),(cutoff,True),(cutoff+0.00000001,True)]:
            with patch.object(self.detector.model,'predict_proba',return_value=np.array([[1-exact,exact]])):
                row=self.detector.predict(features)
            self.assertEqual(row['score'],float(exact))
            self.assertEqual(row['alert'],flag)
            self.assertEqual(row['score']>=cutoff,flag)
    def test_security_headers(self):
        r=self.client.get('/api/health')
        self.assertIn("frame-ancestors 'none'",r.headers['content-security-policy'])
        self.assertEqual(r.headers['cache-control'],'no-store')
        self.assertEqual(r.headers['x-content-type-options'],'nosniff')
    def test_rate_limit(self):
        l=Limit()
        self.assertTrue(l.allows('peer',2));self.assertTrue(l.allows('peer',2));self.assertFalse(l.allows('peer',2));self.assertTrue(l.allows('other',2))
    def test_stress_and_typical(self):
        for scenario in ['stress','typical']:
            r=self.client.post('/api/simulate',headers=self.a,json={'count':12,'scenario':scenario})
            self.assertEqual(r.status_code,200,r.text); self.assertEqual(len(r.json()),12)
    def test_frontend(self):
        r=self.client.get('/')
        if r.status_code==404:self.skipTest('Frontend build not present')
        self.assertEqual(r.status_code,200)
        self.assertIn('FraudShield AI',r.text)
        import re
        for file in re.findall(r'(/assets/[^" ]+)',r.text):
            self.assertEqual(self.client.get(file).status_code,200)
if __name__=='__main__': unittest.main()
