"""Real-replay API contract + persistence/monitoring security regressions."""
import math, os, tempfile, unittest, time, uuid
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from unittest.mock import patch
from fastapi.testclient import TestClient
from fraudshield.api import create_app
from fraudshield.store import Store
from fraudshield.real_api import psi, drift_report, performance_report, MIN_DRIFT_SAMPLES

class FakeRealDetector:
    def __init__(self):
        self.metrics={'winner':'xgboost','threshold':.5,'replay':{'note':'Historical enriched fixture only.'},
                      'reference':{'bins':{'V1':[0.0],'prediction_score':[.5]},
                                   'distributions':{'V1':[.5,.5],'prediction_score':[.5,.5]}}}
        self.replay=[dict(source_index=200+i,time=float(100+i),amount=12.5,features={'V1':float(i%2)-.5},actual=i%3==0) for i in range(64)]
    def transform(self,features): return dict(features)
    def predict(self,features):
        score=.9 if features['V1']>0 else .1
        return {'score':score,'alert':score>=.5,'level':'suspicious' if score>=.5 else 'low',
                'explanations':[dict(feature='V1',label='V1',contribution=features['V1'],direction='raises' if score>=.5 else 'lowers')],
                'inference_ms':1.25}

class RealAPI(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.store=Store(os.getenv('TEST_DATABASE_URL') or 'sqlite:///'+self.tmp.name+'/replay.db')
        self.detector=FakeRealDetector()
        self.client=TestClient(create_app(self.store,object(),self.detector));self.client.__enter__()
        self.a={'X-Demo-Session':'c'*32};self.b={'X-Demo-Session':'d'*32}
        for h in [self.a,self.b]: self.client.delete('/api/real/transactions',headers=h)
    def tearDown(self):
        for h in [self.a,self.b]: self.client.delete('/api/real/transactions',headers=h)
        self.client.__exit__(None,None,None);self.tmp.cleanup()
    def replay(self,n,h=None):
        r=self.client.post('/api/real/replay',headers=h or self.a,json={'count':n})
        self.assertEqual(r.status_code,200,r.text)
        return r.json()
    def test_persisted_replay_cursor_boundaries_and_no_pca_leak(self):
        first=self.replay(12);second=self.replay(4)
        self.assertEqual([x['source_index'] for x in first+second],list(range(200,216)))
        self.assertEqual(first[0]['actual'],1)
        self.assertEqual(first[0]['score'],.1)
        self.assertNotIn('features',first[0]);self.assertNotIn('_bins',first[0])
        rows=self.client.get('/api/real/transactions',headers=self.a).json()
        self.assertEqual([x['source_index'] for x in rows],list(range(215,199,-1)))
        # New Store instance models a fresh worker using the same database.
        other=Store(self.store.url)
        self.assertEqual(other.real_snapshot('c'*32)[0],16)
        for _ in range(4): self.replay(12)
        self.assertEqual(self.replay(1),[])
        self.assertEqual(self.client.get('/api/real/monitoring',headers=self.a).json()['replay'],{'processed':64,'total':64,'remaining':0})
    def test_parallel_batches_have_unique_order(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            batches=list(pool.map(lambda _:self.replay(8),[None,None]))
        self.assertEqual(sorted(x['source_index'] for batch in batches for x in batch),list(range(200,216)))
        self.assertEqual(len(self.client.get('/api/real/transactions',headers=self.a).json()),16)
    def test_first_replay_preserves_recent_requests_until_explicit_reset(self):
        # setUp resets its tokens and thus pre-creates cursors. A new browser
        # first reads the empty ledger before a cursor has ever existed.
        for expired in (False, True):
            token=uuid.uuid4().hex
            headers={'X-Demo-Session':token}
            def stats():
                return self.client.get('/api/real/monitoring',headers=headers).json()['performance']
            if expired:
                with self.store.connect() as c:
                    self.store.execute(c,'INSERT INTO real_replay_state(session_id,cursor,touched) VALUES (?,?,?)',
                                       (token,4,time.time()-86401))
            self.assertEqual(self.client.get('/api/real/transactions',headers=headers).json(),[])
            self.assertEqual(self.client.post('/api/real/replay',headers=headers,json={'count':0}).status_code,422)
            self.assertEqual(stats()['requests'],2)
            self.assertEqual(self.replay(1,headers)[0]['source_index'],200)
            after=stats()
            self.assertEqual((after['requests'],after['errors']),(3,1))
            self.assertAlmostEqual(after['error_rate'],1/3)
            self.assertEqual(self.client.delete('/api/real/transactions',headers=headers).status_code,200)
            self.assertEqual(stats()['requests'],0)
    def test_isolation_and_reset(self):
        self.replay(3);self.replay(2,self.b)
        self.client.delete('/api/real/transactions',headers=self.a)
        self.assertEqual(self.client.get('/api/real/transactions',headers=self.a).json(),[])
        self.assertEqual(len(self.client.get('/api/real/transactions',headers=self.b).json()),2)
        self.assertEqual(self.replay(1)[0]['source_index'],200)
        self.assertEqual(self.client.get('/api/transactions',headers=self.a).json(),[])
    def test_metrics_no_token_and_guarded_writes(self):
        self.assertEqual(self.client.get('/api/real/metrics').json()['winner'],'xgboost')
        self.assertEqual(self.client.get('/api/real/monitoring').status_code,422)
        self.assertEqual(self.client.get('/api/real/transactions',headers={'X-Demo-Session':"a' or 1=1"}).status_code,400)
        self.assertEqual(self.client.post('/api/real/replay',headers={**self.a,'Origin':'https://evil.test'},json={'count':1}).status_code,403)
        for d in [{'count':True},{'count':13},{'count':0},{'features':{'V1':1}}]:
            self.assertEqual(self.client.post('/api/real/replay',headers=self.a,json=d).status_code,422)
        bad=self.client.post('/api/real/replay',headers=self.a,json={'sensitive':'must-not-echo'})
        self.assertNotIn('must-not-echo',bad.text)
        self.assertEqual(self.client.get('/api/real/monitoring',headers=self.a).json()['replay']['processed'],0)
    def test_monitoring_from_observed_rows_and_latency(self):
        self.replay(1)
        m=self.client.get('/api/real/monitoring',headers=self.a).json()
        self.assertEqual(m['drift']['status'],'insufficient')
        self.assertIsNone(m['drift']['prediction']['psi'])
        self.assertEqual(m['performance']['requests'],1)
        self.assertGreaterEqual(m['performance']['p50_ms'],0)
        self.assertEqual(m['performance']['inference_p95_ms'],1.25)
        for _ in range(5):self.replay(12)
        self.client.post('/api/real/replay',headers=self.a,json={'count':0})
        m=self.client.get('/api/real/monitoring',headers=self.a).json()
        self.assertEqual(m['drift']['sample_size'],61)
        self.assertEqual(m['drift']['status'],'stable')
        self.assertEqual(len(m['drift']['history']),1)
        self.assertAlmostEqual(m['drift']['history'][0]['prediction_psi'],0)
        self.assertGreater(m['performance']['errors'],0)
        self.assertGreater(m['performance']['throughput_rps'],0)
        b=self.client.get('/api/real/monitoring',headers=self.b).json()
        self.assertEqual(b['drift']['sample_size'],0)
        self.assertEqual(b['performance']['requests'],0)
        self.assertIsNone(b['performance']['p95_ms'])
        self.assertIn('Historical enriched',m['drift']['replay_note'])
    def test_monitoring_snapshot_consistent_across_concurrent_replay(self):
        # WAL lets an isolated SQLite writer commit while the reader retains
        # its snapshot. PostgreSQL uses the same test through the CI service.
        if not self.store.pg:
            with self.store.connect() as c: c.execute('PRAGMA journal_mode=WAL').fetchone()
        writer=Store(self.store.url)
        writer.ping()
        session='c'*32
        original=self.store.execute
        interleaved=[]
        def execute(c,q,p=()):
            cursor=original(c,q,p)
            if q.startswith('SELECT cursor FROM real_replay_state') and not interleaved:
                interleaved.append(True)
                writer.real_replay(session,1,len(self.detector.replay),
                    lambda start,end:[{'id':'snapshot-interleave','timestamp':'2026-12-30T00:00:00+00:00'}])
                writer.real_record_request(session,200,1.25)
            return cursor
        with patch.object(self.store,'execute',side_effect=execute):
            before=self.store.real_snapshot(session)
        self.assertTrue(interleaved)
        self.assertEqual(before,(0,[],[]))
        after=self.store.real_snapshot(session)
        self.assertEqual(after[0],1)
        self.assertEqual(len(after[1]),1)
        self.assertEqual(len(after[2]),1)

    def test_expired_cursor_and_telemetry_not_returned(self):
        self.replay(3)
        with self.store.connect() as c:
            self.store.execute(c,'UPDATE real_replay_state SET touched=? WHERE session_id=?',(time.time()-86401,'c'*32))
            self.store.execute(c,'UPDATE real_requests SET created=? WHERE session_id=?',(time.time()-301,'c'*32))
        snap=self.client.get('/api/real/monitoring',headers=self.a).json()
        self.assertEqual(snap['replay']['processed'],0)
        self.assertEqual(snap['drift']['sample_size'],0)
        self.assertEqual(snap['performance']['requests'],0)
        self.assertEqual(self.replay(1)[0]['source_index'],200)

    def test_failed_batch_rolls_back_cursor_and_rows(self):
        old=self.detector.predict
        try:
            self.detector.predict=lambda f: (_ for _ in ()).throw(RuntimeError('sensitive reason'))
            r=self.client.post('/api/real/replay',headers=self.a,json={'count':1})
            self.assertEqual(r.status_code,503)
            self.assertNotIn('sensitive reason',r.text)
        finally:self.detector.predict=old
        self.assertEqual(self.replay(1)[0]['source_index'],200)

class MonitoringMath(unittest.TestCase):
    def test_psi_math_and_zero_bins(self):
        self.assertAlmostEqual(psi([.5,.5],[50,50]),0)
        self.assertGreater(psi([.5,.5],[95,5]),.25)
        self.assertTrue(math.isfinite(psi([0,1],[1,99])))
        self.assertIsNone(psi([.5,.5],[0,0]))
    def test_performance_null_when_no_observations(self):
        p=performance_report([],[],0)
        self.assertIsNone(p['error_rate']);self.assertIsNone(p['inference_p50_ms']);self.assertEqual(p['throughput_rps'],0)
