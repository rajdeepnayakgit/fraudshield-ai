"""Serve the actual validation-selected ULB model and exact XGBoost TreeSHAP.

Only bundled trusted JSON artifacts are read. The source CSV is not required
at runtime; no download, pickle loading, fitting or model selection happens
on a public HTTP request.
"""
from __future__ import annotations
import base64, json, math, os, time
from pathlib import Path
from collections.abc import Mapping
import numpy as np
from xgboost import Booster, DMatrix

RAW_FEATURES = ['Time', *(f'V{i}' for i in range(1,29)), 'Amount']
FEATURES = [*(f'V{i}' for i in range(1,29)), 'log_amount', 'time_sin', 'time_cos']

def transform(features:Mapping[str,float]) -> dict[str,float]:
    """Deterministic engineered pre-scale values; the drift baseline uses this space."""
    if not isinstance(features,Mapping) or set(features)!=set(RAW_FEATURES):
        raise ValueError('Expected Time, Amount and all anonymized V1 through V28 features')
    if any(isinstance(value,(bool,np.bool_)) for value in features.values()):
        raise ValueError('Features must be numeric and finite')
    data={k:float(features[k]) for k in RAW_FEATURES}
    if any(not math.isfinite(v) for v in data.values()) or data['Time']<0 or data['Amount']<0:
        raise ValueError('Nonfinite or negative Time/Amount is not valid')
    angle=data['Time']*2*math.pi/86400
    return {**{k:data[k] for k in FEATURES[:28]}, 'log_amount':math.log1p(data['Amount']),
            'time_sin':math.sin(angle), 'time_cos':math.cos(angle)}

def _label(key:str) -> str:
    return {'log_amount':'Log transaction amount','time_sin':'Elapsed day phase (sine)',
            'time_cos':'Elapsed day phase (cosine)'}.get(key,f'{key} (anonymized PCA component)')

class RealDetector:
    """Immutable inference bundle loaded once; concurrent prediction is local."""
    def __init__(self,artifact_dir=None):
        base=Path(artifact_dir or os.getenv('FRAUD_MODEL_DIR',str(Path(__file__).resolve().parents[1]/'artifacts')))
        self.metrics=json.loads((base/'real_metrics.json').read_text(encoding='utf8'))
        manifest=json.loads((base/'real_model.json').read_text(encoding='utf8'))
        self.replay=json.loads((base/'real_replay.json').read_text(encoding='utf8'))
        if manifest.get('features')!=FEATURES or manifest.get('raw_features')!=RAW_FEATURES:
            raise ValueError('Unexpected trained model feature schema')
        if manifest.get('model_type')!=self.metrics.get('winner'):
            raise ValueError('Model artifact and validation winner disagree')
        self.mean=np.asarray(manifest['mean'],dtype=float)
        self.scale=np.asarray(manifest['scale'],dtype=float)
        if self.mean.shape!=(len(FEATURES),) or self.scale.shape!=self.mean.shape or not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all() or not (self.scale>0).all():
            raise ValueError('Invalid fitted scaler')
        self.threshold=float(manifest['threshold'])
        if not 0<=self.threshold<=1 or self.threshold!=self.metrics.get('threshold'):
            raise ValueError('Invalid or mismatched decision threshold')
        if manifest['model_type']!='xgboost':
            # The checked-in validation winner is XGBoost. Fail closed instead of
            # presenting approximate or mislabeled SHAP for an unimplemented learner.
            raise ValueError('This release serves the validated XGBoost TreeSHAP model only')
        self.booster=Booster(params={'nthread':1})
        self.booster.load_model(bytearray(base64.b64decode(manifest['model_ubj_base64'],validate=True)))
        self.booster.set_param({'nthread':1})
        if self.booster.num_features()!=len(FEATURES):
            raise ValueError('Incorrect model feature count')
        if not isinstance(self.replay,list) or not self.replay or len(self.replay)>2000 or len(self.replay)!=self.metrics['replay']['rows']:
            raise ValueError('Unexpected replay artifact')

    @staticmethod
    def transform(features):
        return transform(features)

    def model_input(self,features):
        engineered=transform(features)
        row=np.array([[engineered[k] for k in FEATURES]],dtype=float)
        scaled=(row-self.mean)/self.scale
        if not np.isfinite(scaled).all():
            raise ValueError('Features outside supported numeric range')
        return scaled

    def predict(self,features):
        """Real score and exact signed TreeSHAP contributions in raw log-odds."""
        started=time.perf_counter()
        row=self.model_input(features)
        data=DMatrix(row,nthread=1)
        score=float(self.booster.predict(data)[0])
        contrib=self.booster.predict(data,pred_contribs=True,approx_contribs=False)[0]
        if len(contrib)!=len(FEATURES)+1 or not np.isfinite(contrib).all() or not math.isfinite(score):
            raise ValueError('Invalid model score or TreeSHAP result')
        top=sorted(range(len(FEATURES)),key=lambda i:abs(contrib[i]),reverse=True)[:4]
        explanations=[dict(feature=FEATURES[i],label=_label(FEATURES[i]),contribution=float(contrib[i]),
                           direction='raises' if contrib[i]>0 else ('lowers' if contrib[i]<0 else 'neutral')) for i in top]
        alert=score>=self.threshold
        return dict(score=score,alert=alert,level='suspicious' if alert else ('review' if score>=self.threshold*.5 else 'low'),
                    explanations=explanations,explanation_method='Exact TreeSHAP (XGBoost raw log-odds); PCA components are anonymized and not causal evidence',
                    shap_base_value=float(contrib[-1]),
                    shap_other_contribution=float(sum(contrib[i] for i in range(len(FEATURES)) if i not in top)),
                    inference_ms=(time.perf_counter()-started)*1000)
