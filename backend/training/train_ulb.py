"""Reproduce the real, anonymized ULB credit-card fraud experiment.

Download the original CSV from the documented TensorFlow mirror first.
Only derived metrics, the model and a bounded heldout replay are written.
"""
from __future__ import annotations
import argparse, base64, gzip, hashlib, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             precision_score, recall_score, f1_score, confusion_matrix,
                             roc_curve)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

RAW = ['Time', *(f'V{i}' for i in range(1,29)), 'Amount']
FEATURES = [*(f'V{i}' for i in range(1,29)), 'log_amount', 'time_sin', 'time_cos']
SEED = 42
URL = 'https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv'
SHA = '76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89'
ATTRIBUTION = 'ULB Machine Learning Group / Worldline, Credit Card Fraud Detection (September 2013)'
LICENSE = 'Open Database License (ODbL) 1.0; Database Contents License (DbCL) 1.0'

def sha256(path:Path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def chronological(df:pd.DataFrame):
    """Stable chronological split nearest 60/20/20; never split a timestamp tie."""
    ordered=df.sort_values('Time',kind='stable')
    t=ordered['Time'].to_numpy()
    idx=[0]
    for fraction in (.6,.8):
        pos=int(len(t)*fraction)
        idx.append(int(np.searchsorted(t,t[pos],side='left')))
    idx.append(len(t))
    return [ordered.iloc[l:r].copy() for l,r in zip(idx,idx[1:])]

def engineering(df:pd.DataFrame):
    angle=df['Time'].to_numpy(dtype=float)*2*np.pi/86400
    return np.column_stack([df[[f'V{i}' for i in range(1,29)]].to_numpy(dtype=float),
                            np.log1p(df['Amount'].to_numpy(dtype=float)), np.sin(angle),np.cos(angle)])

def choose_threshold(labels,scores):
    p,r,t=precision_recall_curve(labels,scores)
    f=np.divide(2*p[:-1]*r[:-1],p[:-1]+r[:-1],out=np.zeros(len(t)),where=(p[:-1]+r[:-1])>0)
    candidates=np.flatnonzero(np.isclose(f,f.max(),rtol=0,atol=1e-12))
    # Prefer highest threshold (least alerts) only on exact F1 ties.
    return float(t[candidates[-1]])

def metrics(labels,scores,threshold):
    pred=scores>=threshold
    tn,fp,fn,tp=confusion_matrix(labels,pred,labels=[0,1]).ravel()
    return dict(pr_auc=float(average_precision_score(labels,scores)),
                roc_auc=float(roc_auc_score(labels,scores)),
                precision=float(precision_score(labels,pred,zero_division=0)),
                recall=float(recall_score(labels,pred,zero_division=0)),
                f1=float(f1_score(labels,pred,zero_division=0)),
                confusion=dict(tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp)),
                rows=int(len(labels)),positives=int(labels.sum()),
                flagged=int(pred.sum()),false_positive_rate=float(fp/max(fp+tn,1)),
                false_negative_rate=float(fn/max(fn+tp,1)))

def curve_points(labels,scores):
    p,r,_=precision_recall_curve(labels,scores); fpr,tpr,_=roc_curve(labels,scores)
    def sample(x,y):
        ids=np.unique(np.linspace(0,len(x)-1,min(len(x),200)).astype(int))
        return [[round(float(x[i]),8),round(float(y[i]),8)] for i in ids]
    return dict(pr=sample(r,p),roc=sample(fpr,tpr))

def jsonwrite(path,data):
    path.write_text(json.dumps(data,separators=(',',':'),ensure_ascii=True,allow_nan=False)+'\n',encoding='utf8')

def metadata_for_split(df):
    return dict(rows=int(len(df)),frauds=int(df.Class.sum()),legitimate=int(len(df)-df.Class.sum()),
                prevalence=float(df.Class.mean()),time_start=float(df.Time.iloc[0]),time_end=float(df.Time.iloc[-1]))

def distribution(values,edges):
    ids=np.searchsorted(np.array(edges),values,side='right')
    return (np.bincount(ids,minlength=len(edges)+1)/len(values)).tolist()

def serialize_model(winner,model,scaler,threshold):
    result={'model_type':winner,'features':FEATURES,'raw_features':RAW,'mean':scaler.mean_.tolist(),
            'scale':scaler.scale_.tolist(),'threshold':threshold}
    if winner=='xgboost':
        result['model_ubj_base64']=base64.b64encode(model.get_booster().save_raw(raw_format='ubj')).decode('ascii')
    elif winner=='logistic_regression':
        result['coefficients']=model.coef_[0].tolist()
        result['intercept']=float(model.intercept_[0])
    else:
        trees=[]
        for estimator in model.estimators_:
            t=estimator.tree_
            vals=t.value[:,0,:]
            probs=vals[:,1]/np.maximum(vals.sum(axis=1),1e-15)
            trees.append(dict(left=t.children_left.tolist(),right=t.children_right.tolist(),feature=t.feature.tolist(),
                              threshold=t.threshold.tolist(),value=probs.tolist(),weight=t.weighted_n_node_samples.tolist()))
        data=json.dumps(trees,separators=(',',':'),allow_nan=False).encode()
        result['trees_gzip_base64']=base64.b64encode(gzip.compress(data,compresslevel=9,mtime=0)).decode('ascii')
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--csv',required=True,type=Path)
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'artifacts')
    p.add_argument('--threads',type=int,default=2)
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    checksum=sha256(args.csv)
    if checksum!=SHA: raise ValueError(f'Unexpected dataset checksum {checksum}; expected documented mirror {SHA}')
    df=pd.read_csv(args.csv)
    if len(df)!=284807 or list(df.columns)!=RAW+['Class'] or int(df.Class.sum())!=492 or df.isna().any().any():
        raise ValueError('Unexpected ULB CSV schema, count, labels or missing values')
    if not np.isfinite(df.to_numpy()).all() or (df.Amount<0).any(): raise ValueError('Invalid transaction values')
    train,val,test=chronological(df)
    print('Splits',*[metadata_for_split(x) for x in (train,val,test)],flush=True)
    ytrain,yval,ytest=[a.Class.to_numpy(dtype=int) for a in (train,val,test)]
    xs=[engineering(a) for a in (train,val,test)]
    scaler=StandardScaler().fit(xs[0]); Xtrain,Xval,Xtest=[scaler.transform(x) for x in xs]
    imbalance=float((len(ytrain)-ytrain.sum())/ytrain.sum())
    jobs=max(1,min(4,args.threads))
    models={'logistic_regression':LogisticRegression(class_weight='balanced',max_iter=300,random_state=SEED),
            'random_forest':RandomForestClassifier(n_estimators=64,max_depth=12,min_samples_leaf=2,max_samples=.6,
                        class_weight='balanced_subsample',n_jobs=jobs,random_state=SEED),
            'xgboost':xgb.XGBClassifier(n_estimators=140,max_depth=4,learning_rate=.08,min_child_weight=3,
                        subsample=.8,colsample_bytree=.85,reg_lambda=2.0,scale_pos_weight=imbalance,
                        tree_method='hist',n_jobs=jobs,random_state=SEED,eval_metric='logloss')}
    trained={}; results={}; predictions={}
    # Model/threshold choices strictly on validation; test evaluation only afterwards.
    for name,model in models.items():
        start=time.perf_counter();model.fit(Xtrain,ytrain);elapsed=time.perf_counter()-start
        val_scores=model.predict_proba(Xval)[:,1]
        cutoff=choose_threshold(yval,val_scores)
        trained[name]=model
        results[name]=dict(validation=metrics(yval,val_scores,cutoff),threshold=cutoff,training_seconds=elapsed,
                           imbalance_handling='scale_pos_weight' if name=='xgboost' else 'class_weight',
                           parameters={k:v for k,v in model.get_params().items() if isinstance(v,(int,float,bool,str)) and not (isinstance(v,float) and not np.isfinite(v))})
        print(name,results[name]['validation'], 'threshold',cutoff,'seconds',elapsed,flush=True)
    winner=max(results,key=lambda name:results[name]['validation']['pr_auc']);threshold=results[winner]['threshold']
    print('Validation-selected winner:',winner,flush=True)
    for name,model in trained.items():
        scores=model.predict_proba(Xtest)[:,1];predictions[name]=scores
        results[name]['test']=metrics(ytest,scores,results[name]['threshold'])
        results[name]['test_curves']=curve_points(ytest,scores)
        print(name,'test',results[name]['test'],flush=True)
    train_scores=trained[winner].predict_proba(Xtrain)[:,1]
    # Drift PSI baseline: 10-bin training quantiles, unique finite internal boundaries.
    # Feature PSI uses engineered (pre-scale) features, score PSI uses model scores.
    bins={};distributions={}
    for i,name in enumerate(FEATURES+['prediction_score']):
        values=xs[0][:,i] if name!='prediction_score' else train_scores
        edges=np.unique(np.quantile(values,np.linspace(.1,.9,9)))
        edges=edges[(edges>values.min())&(edges<values.max())]
        bins[name]=edges.tolist()
        distributions[name]=distribution(values,edges)
    score=predictions[winner]; test_pred=score>=threshold
    confusion=results[winner]['test']['confusion']
    # Row-level error analysis: never include transformed PCA vectors or unredacted raw attributes.
    errors=[]
    for kind,mask in [('false_positive',(test_pred)&(ytest==0)),('false_negative',(~test_pred)&(ytest==1))]:
        ids=np.flatnonzero(mask);ordered=ids[np.argsort(score[ids])][::-1] if kind=='false_positive' else ids[np.argsort(score[ids])]
        for i in ordered[:12]:
            r=test.iloc[int(i)]
            errors.append(dict(kind=kind,source_index=int(r.name),time=float(r.Time),amount=float(r.Amount),
                               actual=int(r.Class),prediction=int(test_pred[i]),score=float(score[i])))
    # A bounded deterministic chronological subset distributed over full test, including
    # all positive heldout examples for a useful demo. Label sampling visibly as nonrepresentative.
    # No metrics or reference use this enriched sample; those use full partitions.
    positive=np.flatnonzero(ytest==1)
    regular=np.linspace(0,len(test)-1,min(740,len(test)),dtype=int)
    selected=np.unique(np.concatenate([regular,positive]))
    replay=[]
    regular_set=set(regular.tolist())
    for i in selected:
        r=test.iloc[int(i)]; row={k:float(r[k]) for k in RAW}
        replay.append(dict(source_index=int(r.name),time=row['Time'],amount=row['Amount'],features=row,actual=int(r.Class),sample_kind='systematic' if i in regular_set else 'fraud_example'))
    print('Replay',len(replay),'positives',sum(x['actual'] for x in replay),flush=True)
    meta=dict(dataset=dict(name='ULB Credit Card Fraud Detection',source=URL,source_sha256=checksum,
                           attribution=ATTRIBUTION,reference='https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud',
                           license=LICENSE,total_rows=int(len(df)),rows=int(len(df)),frauds=int(df.Class.sum()),
                           prevalence=float(df.Class.mean()),duplicates=int(df.duplicated().sum()),
                           description='Anonymized historical European transactions over two days; V1–V28 PCA components, Time relative seconds, Amount as supplied. Currency not specified.'),
              features=FEATURES,raw_features=RAW,feature_engineering='V1–V28, log1p(Amount), sine/cosine of elapsed seconds modulo 24h; StandardScaler fit on train only',
              splits={n:metadata_for_split(a) for n,a in zip(('train','validation','test'),(train,val,test))},
              split_method='Stable Time sort; 60/20/20 nearest boundary without timestamp ties; no cross-split timestamp overlap. Exact duplicate rows retained in same timestamp group.',
              selection='Highest validation average precision (PR-AUC/AP); threshold maximizes validation F1; no test-derived tuning.',
              winner=winner,threshold=threshold,score_note='Uncalibrated class-weighted model score; not a calibrated fraud probability or banking decision.',shap_note='XGBoost exact TreeSHAP on raw log-odds; PCA features are anonymized and contributions are not causal.',models=results,test=results[winner]['test'],validation=results[winner]['validation'],
              error_analysis=dict(confusion=confusion,false_positives=confusion['fp'],false_negatives=confusion['fn'],
                                  examples=errors,examples_note='Worst up to 12 high-score FPs and 12 low-score FNs from full heldout test; selected after evaluation for analysis only.'),
              reference=dict(bins=bins,distributions=distributions,period='train',feature_space='engineered_unscaled'),
              replay=dict(rows=len(replay),frauds=sum(x['actual'] for x in replay),systematic_rows=len(regular_set),additional_fraud_rows=len(replay)-len(regular_set),note='Fraud-enriched historical sample; not a representative production stream. PSI is affected by this sample construction.',selection='Evenly spaced held-out observations plus all positive held-out examples; sorted by original timestamp. Fraud-enriched demonstration sample, not a population sample; PSI on replay can reflect sample selection.',full_heldout_rows=len(test)),
              versions=dict(numpy=np.__version__,pandas=pd.__version__,scikit_learn=sklearn.__version__,xgboost=xgb.__version__),seed=SEED)
    jsonwrite(args.out/'real_metrics.json',meta)
    jsonwrite(args.out/'real_model.json',serialize_model(winner,trained[winner],scaler,threshold))
    jsonwrite(args.out/'real_replay.json',replay)
    print('Artifacts',[(p.name,p.stat().st_size) for p in args.out.glob('real_*.json')],flush=True)

if __name__=='__main__':main()
