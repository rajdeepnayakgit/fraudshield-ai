"""Bounded anonymized historical replay and session-local evaluation; not bank traffic."""
from bisect import bisect_right
from datetime import datetime, timezone, timedelta
import math, threading, time, uuid
from collections import defaultdict
from fastapi import Depends, HTTPException
from pydantic import BaseModel, Field, ConfigDict

MIN_DRIFT_SAMPLES = 50
DRIFT_WINDOW = 200
HISTORY_WINDOW = 50
PERFORMANCE_WINDOW_SECONDS = 300
PREDICTION_FEATURE = 'prediction_score'
REPLAY_METHODS = {('GET','/api/real/transactions'), ('POST','/api/real/replay')}

class ReplayBatch(BaseModel):
    model_config = ConfigDict(extra='forbid',strict=True)
    count:int = Field(default=1,ge=1,le=12)

def public_row(row):
    return {key:value for key,value in row.items() if not key.startswith('_')}

def percentile(values, fraction):
    ordered=sorted(values)
    if not ordered: return None
    position=(len(ordered)-1)*fraction
    index=int(position)
    return round(ordered[index]+(ordered[min(index+1,len(ordered)-1)]-ordered[index])*(position-index),3)

def psi(expected, counts, epsilon=1e-6):
    """Population stability index using fixed training bins and smoothed proportions."""
    if len(expected)!=len(counts) or not expected or sum(counts)<=0 or sum(expected)<=0:
        return None
    e=[max(float(p)/sum(expected),epsilon) for p in expected]
    o=[max(float(n)/sum(counts),epsilon) for n in counts]
    e=[p/sum(e) for p in e];o=[p/sum(o) for p in o]
    return max(0.0,float(sum((q-p)*math.log(q/p) for p,q in zip(e,o))))

def drift_status(value):
    if value is None: return 'insufficient'
    if value>=.25: return 'alert'
    if value>=.10: return 'watch'
    return 'stable'

def drift_values(rows,reference):
    features=[]
    for feature,expected in reference.get('distributions',{}).items():
        indices=[row.get('_bins',{}).get(feature) for row in rows]
        indices=[n for n in indices if isinstance(n,int) and 0<=n<len(expected)]
        value=None
        if len(indices)>=MIN_DRIFT_SAMPLES:
            counts=[0]*len(expected)
            for n in indices: counts[n]+=1
            value=psi(expected,counts)
        features.append({'feature':feature,'psi':None if value is None else round(value,4),'status':drift_status(value),'sample_size':len(indices)})
    return features

def drift_report(rows,reference):
    recent=rows[-DRIFT_WINDOW:]
    samples=drift_values(recent,reference)
    prediction=next((x for x in samples if x['feature']==PREDICTION_FEATURE),{'feature':PREDICTION_FEATURE,'psi':None,'status':'insufficient','sample_size':0})
    features=[x for x in samples if x['feature']!=PREDICTION_FEATURE]
    max_psi=max((x['psi'] for x in samples if x['psi'] is not None),default=None)
    # Observed historical windows, not simulated time series. Only complete,
    # sequential windows contribute to historical drift values.
    history=[]
    grouped=defaultdict(list)
    for offset,row in enumerate(rows):
        grouped[row.get('_seq',offset)//HISTORY_WINDOW].append(row)
    for chunk in grouped.values():
        if len(chunk)!=HISTORY_WINDOW: continue
        vals=drift_values(chunk,reference)
        pred=next((x['psi'] for x in vals if x['feature']==PREDICTION_FEATURE),None)
        max_feature=max((x['psi'] for x in vals if x['feature']!=PREDICTION_FEATURE and x['psi'] is not None),default=None)
        history.append({'timestamp':chunk[-1]['timestamp'],'sample_size':len(chunk),'prediction_psi':pred,'max_feature_psi':max_feature})
    return {'reference':'training','sample_size':len(recent),'min_samples':MIN_DRIFT_SAMPLES,
            'window_size':DRIFT_WINDOW,'retained_rows':len(rows),'history_window_size':HISTORY_WINDOW,'status':drift_status(max_psi),'features':features,'prediction':prediction,'history':history}

def performance_report(requests,rows,now):
    errors=sum(1 for row in requests if row['status']>=400)
    api_times=[row['latency_ms'] for row in requests]
    cutoff=now-PERFORMANCE_WINDOW_SECONDS
    inf_times=[]
    for row in rows:
        try:
            created=datetime.fromisoformat(row['timestamp']).timestamp()
            if created>=cutoff and math.isfinite(row['inference_ms']): inf_times.append(row['inference_ms'])
        except (TypeError,KeyError,ValueError): continue
    count=len(requests)
    return {'requests':count,'errors':errors,'error_rate':errors/count if count else None,
            'throughput_rps':round(count/PERFORMANCE_WINDOW_SECONDS,4),
            'p50_ms':percentile(api_times,.50),'p95_ms':percentile(api_times,.95),
            'inference_p50_ms':percentile(inf_times,.50),'inference_p95_ms':percentile(inf_times,.95),
            'inferences':len(inf_times),'window_seconds':PERFORMANCE_WINDOW_SECONDS,'sample_cap':300,'possibly_truncated':count>=300,
            'scope':'real replay POST and ledger GET; bounded recent samples; excludes monitoring/metrics/reset, cross-origin/rate-limited denials and telemetry persistence time'}

def build_replay_row(detector,entry,timestamp):
    pred=detector.predict(entry['features'])
    # Store only the histogram bucket indices for live PSI, not a verbatim
    # copy of anonymized PCA inputs. No transaction identifier from a bank.
    values=detector.transform(entry['features'])
    values=dict(values)
    values[PREDICTION_FEATURE]=float(pred['score'])
    reference=detector.metrics.get('reference',{})
    bins={}
    for key,edges in reference.get('bins',{}).items():
        value=values.get(key)
        if value is not None and math.isfinite(float(value)):
            bins[key]=bisect_right(edges,float(value))
    explanation_fields={key:pred[key] for key in ('explanation_method','shap_base_value','shap_other_contribution') if key in pred}
    return {'id':'REPLAY-'+uuid.uuid4().hex[:16],'timestamp':timestamp,
            'source_index':int(entry['source_index']),'source_time':float(entry['time']),
            'amount':float(entry['amount']),'actual':int(entry['actual']),
            'score':float(pred['score']),'alert':bool(pred['alert']),'level':str(pred['level']),
            'explanations':pred['explanations'],'inference_ms':float(pred['inference_ms']),
            '_bins':bins,**explanation_fields}

def configure_real_routes(app,session,real_detector=None):
    # Lazy load isolated from the legacy detector. A missing or corrupt real
    # artifact must not disable working synthetic routes or the dashboard.
    model_lock=threading.Lock()
    app.state.real_detector=real_detector
    def detector():
        instance=app.state.real_detector
        if instance is None:
            with model_lock:
                instance=app.state.real_detector
                if instance is None:
                    try:
                        from .real_model import RealDetector
                        instance=RealDetector()
                    except Exception:
                        raise HTTPException(503,'Real model artifacts unavailable. Please retry.')
                    app.state.real_detector=instance
        return instance

    @app.get('/api/real/metrics')
    def real_metrics(): return detector().metrics

    @app.get('/api/real/transactions')
    def real_rows(s=Depends(session)):
        return [public_row(row) for row in app.state.store.real_rows(s)]

    @app.post('/api/real/replay')
    def replay(body:ReplayBatch,s=Depends(session)):
        d=detector()
        def score(start,end):
            now=datetime.now(timezone.utc)
            return [{**build_replay_row(d,d.replay[index],(now+timedelta(microseconds=index-start)).isoformat(timespec='microseconds')),'_seq':index} for index in range(start,end)]
        rows=app.state.store.real_replay(s,body.count,len(d.replay),score)
        return [public_row(row) for row in rows]

    @app.delete('/api/real/transactions')
    def reset_real(s=Depends(session)):
        app.state.store.real_reset(s)
        return {'cleared':True}

    @app.get('/api/real/monitoring')
    def monitor(s=Depends(session)):
        d=detector()
        cursor,rows,requests=app.state.store.real_snapshot(s,PERFORMANCE_WINDOW_SECONDS)
        chronological=list(reversed(rows))
        total=len(d.replay)
        return {'replay':{'processed':cursor,'total':total,'remaining':max(0,total-cursor)},
                'drift':{**drift_report(chronological,d.metrics.get('reference',{})),
                         'replay_note':d.metrics.get('replay',{}).get('note','Historical sample only; not live bank traffic.'),
                         'replay_selection':d.metrics.get('replay',{}).get('selection','Historical sample only; not live bank traffic.')},
                'performance':performance_report(requests,chronological,time.time())}
