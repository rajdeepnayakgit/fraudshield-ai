"""Deterministic synthetic dataset, leakage-free validation, XGBoost explanations."""
from pathlib import Path
import json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
    recall_score, f1_score, confusion_matrix, brier_score_loss, accuracy_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier, DMatrix
FEATURES=['amount','hour','account_age_days','transactions_last_hour','failed_attempts','new_device','international','merchant_risk','distance_km']
LABELS=['Amount','Hour of day','Account age','Recent transaction count','Failed attempts','New device','International payment','Merchant risk','Distance from usual location']
DIR=Path(os.environ.get('FRAUD_MODEL_DIR',Path(__file__).resolve().parents[1]/'artifacts'))
def synthetic(n=24000, seed=42):
    r=np.random.default_rng(seed)
    amount=np.minimum(r.lognormal(4.1,1.1,n), 25000)
    hour=r.integers(0,24,n)
    age=r.integers(1,2500,n)
    velocity=r.poisson(1.8,n)
    failed=r.poisson(.35,n)
    device=r.binomial(1,.11,n)
    international=r.binomial(1,.12,n)
    merchant=r.beta(1.4,4.8,n)
    distance=np.minimum(r.exponential(75,n),9000)
    # Mix of independent noisy signals and nonlinear interactions. Labels sampled,
    # not encoded as a feature. This is illustrative, not bank/customer data.
    unusual=r.random(n)<.14
    amount=np.minimum(amount*np.where(unusual, r.uniform(3,15,n),1),25000)
    velocity+=unusual*r.integers(1,9,n)
    distance=np.minimum(distance+unusual*r.uniform(0,2400,n),9000)
    night=((hour<5)|(hour>22))
    z=-5.6 + .8*np.log1p(amount/90)+.3*velocity+.6*failed+1.1*device+.45*international+2.2*merchant+ .7*night+.65*(age<30)+.65*(distance>500)+.75*(device*international)+.55*((velocity>5)&(amount>300))+r.normal(0,.55,n)
    p=1/(1+np.exp(-z))
    y=r.binomial(1,p)
    return pd.DataFrame(dict(zip(FEATURES,[amount,hour,age,velocity,failed,device,international,merchant,distance]))), y
def scores(y,p,t):
    pred=(p>=t).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(roc_auc=float(roc_auc_score(y,p)),pr_auc=float(average_precision_score(y,p)),
      precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),
      f1=float(f1_score(y,pred,zero_division=0)),accuracy=float(accuracy_score(y,pred)),brier=float(brier_score_loss(y,p)),
      confusion={'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)})
def choose(y,p):
    return float(max(np.arange(.05,.96,.01),key=lambda t:f1_score(y,p>=t,zero_division=0)))
def train():
    DIR.mkdir(parents=True,exist_ok=True)
    x,y=synthetic()
    xdev,xt,ydev,yt=train_test_split(x,y,test_size=.2,random_state=42,stratify=y)
    xtr,xv,ytr,yv=train_test_split(xdev,ydev,test_size=.25,random_state=43,stratify=ydev)
    baseline=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,random_state=42))
    baseline.fit(xtr,ytr)
    model=XGBClassifier(n_estimators=150,max_depth=3,learning_rate=.065,subsample=.9,colsample_bytree=.9,
        reg_lambda=2,random_state=42,n_jobs=2,eval_metric='logloss',tree_method='hist')
    model.fit(xtr,ytr)
    t=choose(yv,model.predict_proba(xv)[:,1]); bt=choose(yv,baseline.predict_proba(xv)[:,1])
    metrics={'dataset':'Synthetic financial transaction simulation','seed':42,'train':len(xtr),'validation':len(xv),'test':len(xt),'test_fraud_count':int(sum(yt)),'prevalence':float(np.mean(yt)),
       'threshold':t,'baseline_threshold':bt,'model':'XGBoost','xgboost':scores(yt,model.predict_proba(xt)[:,1],t),
       'logistic_regression':scores(yt,baseline.predict_proba(xt)[:,1],bt),'features':FEATURES,
       'limitation':'Synthetic holdout only; not a production fraud model or calibrated real-world probability.'}
    model.save_model(DIR/'xgboost.json')
    (DIR/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    return metrics
class Detector:
    def __init__(self):
        if not (DIR/'xgboost.json').exists() or not (DIR/'metrics.json').exists(): train()
        self.metrics=json.loads((DIR/'metrics.json').read_text())
        self.model=XGBClassifier(); self.model.load_model(DIR/'xgboost.json'); self.model.set_params(n_jobs=2)
    def predict(self, features):
        x=pd.DataFrame([[features[k] for k in FEATURES]],columns=FEATURES)
        p=float(self.model.predict_proba(x)[0,1]); cutoff=self.metrics['threshold']
        contrib=self.model.get_booster().predict(DMatrix(x),pred_contribs=True)[0]
        ix=sorted(range(len(FEATURES)),key=lambda i:abs(contrib[i]),reverse=True)[:4]
        return {'score':round(p,5),'alert':p>=cutoff,
           'level':'high' if p>=cutoff else ('review' if p>=cutoff*.5 else 'low'),
           'explanations':[{'feature':FEATURES[i],'label':LABELS[i],'value':round(float(features[FEATURES[i]]),2),
              'contribution':round(float(contrib[i]),5),'direction':'raises' if contrib[i]>0 else 'lowers'} for i in ix],
           'explanation_method':'TreeSHAP contributions to raw model log-odds; not causal evidence'}
if __name__=='__main__': print(json.dumps(train(),indent=2))
