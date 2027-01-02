import React,{useEffect,useRef,useState} from 'react';

// Display only server-provided measured values. null/undefined/non-finite values are not zero.
const number=(v,digits=0)=>Number.isFinite(v)?new Intl.NumberFormat('en-IN',{minimumFractionDigits:digits,maximumFractionDigits:digits}).format(v):'—';
const fixed=(v,digits=3)=>Number.isFinite(v)?v.toFixed(digits):'—';
const pct=v=>Number.isFinite(v)?(v*100).toFixed(1)+'%':'—';
const precisePct=(v,digits=4)=>Number.isFinite(v)?(v*100).toFixed(digits)+'%':'—';
const ratio=(a,b)=>Number.isFinite(a)&&Number.isFinite(b)&&b>0?a/b:null;
const MODEL_NAMES={logistic_regression:'Logistic Regression',random_forest:'Random Forest',xgboost:'XGBoost'};
const modelName=x=>MODEL_NAMES[x]||x||'Not available';
const GOLDEN_FIELDS=[['pr_auc','PR-AUC'],['roc_auc','ROC-AUC'],['precision','Precision'],['recall','Recall'],['f1','F1-score']];
const elapsed=s=>Number.isFinite(s)?`${Math.floor(s/3600)}h ${String(Math.floor(s%3600/60)).padStart(2,'0')}m ${String(Math.floor(s%60)).padStart(2,'0')}s`:'—';
const stamp=t=>t&&!Number.isNaN(new Date(t).valueOf())?new Date(t).toLocaleString():'—';
const isFraud=r=>r.actual===1;
const hasActual=r=>r.actual===0||r.actual===1;
const actualLabel=r=>hasActual(r)?isFraud(r)?'Fraud':'Legitimate':'Unavailable';
const outcome=r=>!hasActual(r)?'Unknown':r.alert?(isFraud(r)?'True positive':'False positive'):(isFraud(r)?'False negative':'True negative');
const toneFor=r=>!hasActual(r)?'review':r.alert!==isFraud(r)?'high':'low';
const alertsLabel=r=>r.alert?'Flagged':'Not flagged';
const orderedModels=models=>Object.keys(MODEL_NAMES).filter(k=>models?.[k]).map(k=>[k,models[k]]);
const confusionOf=m=>{const c=m?.confusion||m?.confusion_matrix;return Array.isArray(c)&&c.length===2&&Array.isArray(c[0])&&Array.isArray(c[1])?{tn:c[0][0],fp:c[0][1],fn:c[1][0],tp:c[1][1]}:c||{};};
const splitCount=v=>typeof v==='number'?v:v?.rows??v?.count??v?.n??v?.size;
const psiClass=status=>['high','alert','significant','critical','drift'].includes(String(status).toLowerCase())?'high':['low','stable','ok','small','normal','no_drift'].includes(String(status).toLowerCase())?'low':'review';
const psiStatus=status=>typeof status==='string'?status.replaceAll('_',' '):'Unavailable';
const PAGE_SIZE=50;
// A tick uses three requests (replay, ledger and monitoring). Leave room
// under the 60/minute limit for startup, navigation and manual actions.
const REPLAY_INTERVAL_MS=4000;

function Brand(){return <div className="brand"><span className="logo" aria-label="FraudShield shield"><svg width="26" height="26" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 2.5 21 6v5.8c0 4.8-3.5 7.9-9 10-5.5-2.1-9-5.2-9-10V6l9-3.5Z" stroke="currentColor" strokeWidth="1.9" strokeLinejoin="round"/><path d="m7.6 12 3 3 5.8-6" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/></svg></span><div>FraudShield<span> AI</span><small>RISK OPERATIONS</small></div></div>}

function Detail({row,close,threshold,riskScore,metrics}){
 if(!row)return null;
 const explanations=Array.isArray(row.explanations)?row.explanations:[];
 const maxContribution=Math.max(0,...explanations.map(e=>Number.isFinite(e.contribution)?Math.abs(e.contribution):0));
 const method=row.explanation_method||metrics?.explanation_method||metrics?.shap_method||metrics?.explanations?.method||'SHAP';
 const scale=metrics?.explanation_scale||metrics?.shap_scale||metrics?.explanations?.scale;
 return <section id="transaction-detail" className="panel detail" tabIndex="-1" aria-label="Historical transaction explanation">
   <div className="panelhead"><div><div className="eyebrow">SELECTED HELD-OUT RECORD</div><h2>{row.id}</h2></div><button className="ghost" onClick={close}>Close</button></div>
   <div className="detailscore real-detailscore"><div><span>Model score</span><strong>{riskScore(row,threshold)}</strong></div><div><span>Predicted</span><b>{alertsLabel(row)}</b></div><div><span>Actual historical label</span><b>{actualLabel(row)}</b></div><span className={'badge '+toneFor(row)}>{outcome(row)}</span></div>
   <div className="featuregrid"><div><small>Dataset amount (source units)</small><b>{number(row.amount,2)}</b></div><div><small>Dataset elapsed time</small><b>{elapsed(row.source_time)}</b></div><div><small>Source row index</small><b>{number(row.source_index)}</b></div><div><small>Measured inference</small><b>{fixed(row.inference_ms,2)} ms</b></div></div>
   <h3>Why this score? — {method}</h3><p className="muted">{metrics?.shap_note||'Signed feature contributions for this model prediction.'}{scale?' · '+scale:''} Positive values raise the modeled output; negative values lower it. The four largest-magnitude contributions are shown; not causal proof of fraud.</p>{(Number.isFinite(row.shap_base_value)||Number.isFinite(row.shap_other_contribution))&&<p className="muted">TreeSHAP base: {fixed(row.shap_base_value,4)} · Other feature contributions: {fixed(row.shap_other_contribution,4)} · Raw log-odds</p>}
   {explanations.length?<div className="contrib">{explanations.map((e,i)=>{const val=e.contribution;return <div key={(e.feature||e.label||'feature')+'-'+i}><div><span>{e.label||e.feature||'Feature'}</span><b className={val>0?'red':'green'}>{Number.isFinite(val)?(val>0?'+':'')+val.toFixed(4):'—'}</b></div><div className="bar"><i className={val>0?'rise':'fall'} style={{width:(Number.isFinite(val)&&maxContribution>0?Math.abs(val)/maxContribution*100:0)+'%'}}/></div></div>})}</div>:<p className="empty">No explanation returned for this record.</p>}
   <p className="muted">ULB features are anonymized PCA components. No cardholder or merchant identifiers are exposed. Amount shown in dataset units; source time is relative, not a live clock.</p>
 </section>
}

const CURVE_COLORS={logistic_regression:'#8eb4ff',random_forest:'#ffc17c',xgboost:'#45dcb9'};
function ModelCurve({models,kind}){
 const width=450,height=215,x=p=>48+p*370,y=p=>164-p*143;
 const available=models.filter(([,m])=>Array.isArray(m.test_curves?.[kind])&&m.test_curves[kind].some(p=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite)));
 if(!available.length)return <div className="empty">No measured curve returned.</div>;
 return <><div className="chart"><svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={kind==='pr'?'Measured held-out precision recall curves':'Measured held-out ROC curves'}>
 {[0,.25,.5,.75,1].map(t=><g key={t}><line x1={x(0)} x2={x(1)} y1={y(t)} y2={y(t)} stroke="#31445a" strokeDasharray="4 5"/><text x="6" y={y(t)+4} fill="#a6b7cb" fontSize="10">{t}</text><text x={x(t)} y="180" textAnchor="middle" fill="#a6b7cb" fontSize="10">{t}</text></g>)}
 {available.map(([id,m])=>{let pts=m.test_curves[kind].filter(p=>Array.isArray(p)&&p.length===2&&p.every(v=>Number.isFinite(v)&&v>=0&&v<=1));return pts.length>1?<polyline key={id} points={pts.map(([a,b])=>`${x(a)},${y(b)}`).join(' ')} fill="none" stroke={CURVE_COLORS[id]} strokeWidth="2"/>:null})}
 <text x="232" y="203" textAnchor="middle" fontSize="11" fill="#b1c2d5">{kind==='pr'?'Recall':'False positive rate'}</text><text x="6" y="12" fontSize="11" fill="#b1c2d5">{kind==='pr'?'Precision':'True positive rate'}</text></svg></div><div className="history-legend">{available.map(([id])=><span className="model-curve-legend" key={id}><i style={{background:CURVE_COLORS[id]}}/>{modelName(id)}</span>)}</div></>
}
function ErrorExamples({examples,description}){
 const rows=Array.isArray(examples)?examples:[];
 return <section className="panel"><h2>Held-out error examples</h2><p>{description||'Selected error examples from the untouched test split; not a random sample and not a complete ledger.'}</p>{rows.length?<div className="tablewrap"><table aria-label="Held-out classification error examples"><thead><tr><th>Error</th><th>Source row</th><th>Elapsed time</th><th>Amount</th><th>Actual</th><th>Predicted</th><th>Score</th></tr></thead><tbody>{rows.map((e,i)=><tr key={String(e.source_index)+'-'+i}><td>{String(e.kind||'').replaceAll('_',' ')||'—'}</td><td>{number(e.source_index)}</td><td>{elapsed(e.time)}</td><td>{number(e.amount,2)}</td><td>{e.actual===1?'Fraud':e.actual===0?'Legitimate':'—'}</td><td>{e.prediction===1||e.prediction===true?'Flagged':e.prediction===0||e.prediction===false?'Not flagged':'—'}</td><td>{pct(e.score)}</td></tr>)}</tbody></table></div>:<div className="empty">No error example records returned.</div>}</section>
}
function ModelEvaluation({metrics,Stat}){
 const models=orderedModels(metrics?.models);
 const best=metrics?.winner;
 const selected=models.find(([id])=>id===best)?.[1];
 const winnerTest=selected?.test;
 const confusion=confusionOf(winnerTest);
 const {tp,tn,fp,fn}=confusion;
 const totals=[tp,tn,fp,fn].every(Number.isFinite)?tp+tn+fp+fn:null;
 const train=splitCount(metrics?.splits?.train),validation=splitCount(metrics?.splits?.validation||metrics?.splits?.val),test=splitCount(metrics?.splits?.test);
 const data=metrics?.dataset||{};
 return <>
  <div className="stream-note" role="status"><span className="badge review">Replay paused</span><span>Replay is paused outside Overview. An already-started request may finish. Return to Overview to start again.</span></div>
  <div className="stats"><Stat label="Selected model" value={modelName(best)} hint="Chosen on validation PR-AUC"/><Stat label="Test PR-AUC" value={fixed(winnerTest?.pr_auc)} hint="Average precision · held-out"/><Stat label="Test ROC-AUC" value={fixed(winnerTest?.roc_auc)} hint="Discrimination · held-out"/><Stat label="Validation threshold" value={precisePct(metrics?.threshold,4)} hint="Fixed prior to evaluating test"/></div>
  <section className="panel"><div className="eyebrow">MEASURED HOLDOUT BENCHMARK</div><h2>Model comparison</h2><p>Chronological holdout from historical ULB data. Selection and threshold tuning use validation only; held-out metrics do not determine the winner. PR-AUC is average precision.</p>
   {!models.length?<div className="empty">Measured model comparison unavailable. Retry connection.</div>:<>
    <div className="tablewrap"><table aria-label="Measured model benchmark"><thead><tr><th>Metric</th>{models.map(([id])=><th key={id}>{modelName(id)} {id===best&&<span className="badge low">Selected</span>}</th>)}</tr></thead><tbody>
     <tr><th scope="row">Validation PR-AUC</th>{models.map(([id,m])=><td key={id}>{fixed(m.validation?.pr_auc)}</td>)}</tr>
     <tr><th scope="row">Validation threshold</th>{models.map(([id,m])=><td key={id}>{precisePct(m.threshold,6)}</td>)}</tr>
     {GOLDEN_FIELDS.map(([k,label])=><tr key={k}><th scope="row">Test {label}</th>{models.map(([id,m])=><td key={id}>{fixed(m.test?.[k])}</td>)}</tr>)}
    </tbody></table></div>
    <div className="benchmark-chart" aria-label="Measured test metric charts">{GOLDEN_FIELDS.map(([k,label])=><section key={k} className="benchmark-group"><h3>{label}</h3>{models.map(([id,m])=>{const v=m.test?.[k];return <div key={id} className="benchmark-row"><span>{modelName(id)}{id===best?' · selected':''}</span><div className="benchmark-track"><i className={id===best?'winner':'other'} style={{width:(Number.isFinite(v)?Math.min(1,Math.max(0,v))*100:0)+'%'}}/></div><b>{fixed(v)}</b></div>})}</section>)}</div>
   </>}
   <div className="model-curves"><section><h3>Precision-recall curves</h3><ModelCurve models={models} kind="pr"/></section><section><h3>ROC curves</h3><ModelCurve models={models} kind="roc"/></section></div><p className="muted">Chronological splits: train {number(train)} · validation {number(validation)} · untouched test {number(test)}. Source transactions: {number(data.rows??data.transactions??data.total_rows??data.total)}. Historical replay is a bounded, fraud-enriched test subset, not the full training or test data.</p><p className="muted">Fraud prevalence: {precisePct(data.prevalence)} · historical fraud labels: {number(data.frauds)}. Split rule: {metrics?.split_method||'—'}. Selection: {metrics?.selection||'—'}.</p>
  </section>
  <section className="panel"><div className="eyebrow">ERROR ANALYSIS · {modelName(best).toUpperCase()}</div><h2>Confusion matrix</h2><p>Selected model, held-out chronological test, using its validation-selected cutoff. Rows are actual classes; columns are predicted classes.</p>
    <div className="matrix-wrap"><table className="matrix" aria-label="Holdout confusion matrix"><thead><tr><th>Actual / predicted</th><th>Legitimate</th><th>Fraud</th></tr></thead><tbody><tr><th scope="row">Legitimate</th><td className="correct">{number(tn)} <small>True negatives</small></td><td className="incorrect">{number(fp)} <small>False positives</small></td></tr><tr><th scope="row">Fraud</th><td className="incorrect">{number(fn)} <small>False negatives</small></td><td className="correct">{number(tp)} <small>True positives</small></td></tr></tbody></table></div>
    <div className="confusion"><Stat label="False positives" value={number(fp)} hint="Legitimate records flagged" tone="red"/><Stat label="False positive rate" value={precisePct(ratio(fp,Number.isFinite(tn)&&Number.isFinite(fp)?tn+fp:null))} hint="FP / actual legitimate" tone="red"/><Stat label="False negatives" value={number(fn)} hint="Historical fraud missed" tone="red"/><Stat label="False negative rate" value={pct(ratio(fn,Number.isFinite(tp)&&Number.isFinite(fn)?tp+fn:null))} hint="FN / actual fraud" tone="red"/></div>
    <p className="muted">Held-out labels: {number(totals)}. Actual fraud: {number(Number.isFinite(tp)&&Number.isFinite(fn)?tp+fn:null)}. Precision: {pct(winnerTest?.precision)}; recall: {pct(winnerTest?.recall)}. False positives represent possible unnecessary reviews; false negatives represent missed historical fraud. No live banking decision or financial loss estimate is inferred.</p>
  </section>
  <ErrorExamples examples={metrics?.error_analysis?.examples} description={metrics?.error_analysis?.examples_note}/><section className="panel"><h2>Dataset & interpretation</h2><p>ULB Credit Card Fraud dataset; historical, anonymized and highly imbalanced. Source features include transformed PCA values, elapsed time and amount. No cardholder identity or actual merchant info is displayed.</p><p className="muted">Attribution: {data.attribution||'ULB Machine Learning Group'}. {data.reference||''} {data.license||''}</p><p className="muted">This is a production-style portfolio replay, not a validated banking system. {metrics?.score_note||'Scores are not necessarily calibrated probabilities.'} a reported classification is not proof of fraud. Live replay behavior and historical test evaluation are measured separately.</p></section>
 </>
}

function DriftHistory({history}){
 const points=Array.isArray(history)?history.slice(-20):[];
 const valid=points.filter(p=>Number.isFinite(p.prediction_psi)||Number.isFinite(p.max_feature_psi));
 if(!valid.length)return <div className="empty">No usable drift history yet. Replay more held-out records.</div>;
 const top=Math.max(.3,...valid.flatMap(p=>[p.prediction_psi,p.max_feature_psi].filter(Number.isFinite)));
 const width=680,height=176,x=i=>60+i*590/Math.max(1,points.length-1),y=n=>140-(n/top)*115;
 const plot=(key,color)=>points.map((row,i)=>Number.isFinite(row[key])?<g key={key+'-'+i}><circle cx={x(i)} cy={y(row[key])} r="3" fill={color}><title>{stamp(row.timestamp)} · {fixed(row[key])}</title></circle>{i>0&&Number.isFinite(points[i-1][key])&&<line x1={x(i-1)} y1={y(points[i-1][key])} x2={x(i)} y2={y(row[key])} stroke={color} strokeWidth="2"/>}</g>:null);
 return <><div className="chart"><svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Measured prediction PSI and maximum feature PSI snapshots">{[0,.1,.25,top].filter((v,i,a)=>a.indexOf(v)===i).map(v=><g key={v}><line x1="60" x2="650" y1={y(v)} y2={y(v)} stroke={v===.25?'#f5c66e':'#29445a'} strokeDasharray="4 5"/><text x="4" y={y(v)+4} fontSize="11" fill="#a6b7cb">{fixed(v,2)}</text></g>)}{plot('prediction_psi','#45dcb9')}{plot('max_feature_psi','#8eb4ff')}<text x="60" y="165" fill="#a6b7cb" fontSize="10">Earlier snapshots</text><text x="650" y="165" fill="#a6b7cb" fontSize="10" textAnchor="end">Latest</text></svg></div><div className="history-legend"><span className="history-pred">Prediction PSI</span><span className="history-feature">Max feature PSI</span><span className="history-limit">0.25 reference line</span></div><div className="tablewrap"><table aria-label="Drift snapshot history"><thead><tr><th>Snapshot</th><th>Sample</th><th>Prediction PSI</th><th>Max feature PSI</th></tr></thead><tbody>{points.slice(-8).reverse().map((p,i)=><tr key={p.timestamp+'-'+i}><td>{stamp(p.timestamp)}</td><td>{number(p.sample_size)}</td><td>{fixed(p.prediction_psi)}</td><td>{fixed(p.max_feature_psi)}</td></tr>)}</tbody></table></div></>
}

function Monitoring({monitor,Stat,refresh,busy,health,error}){
 const drift=monitor?.drift||{}, perf=monitor?.performance||{};
 const features=Array.isArray(drift.features)?drift.features:[];
 const prediction=drift.prediction||{};
 const ready=Number.isFinite(drift.sample_size)&&Number.isFinite(drift.min_samples)&&drift.sample_size>=drift.min_samples;
 const series=features.filter(f=>Number.isFinite(f.psi));
 return <>
 <div className="stream-note" role="status"><span className="badge review">Replay paused</span><span>Monitoring is scoped to this replay session. Refresh to obtain measured data; old or missing samples are not substituted with estimates.</span></div>
 <div className="stats"><Stat label="Prediction PSI" value={fixed(prediction.psi)} hint={psiStatus(prediction.status)} tone={psiClass(prediction.status)==='high'?'red':undefined}/><Stat label="Maximum feature PSI" value={fixed(series.length?Math.max(...series.map(f=>f.psi)):null)} hint="Across measured features"/><Stat label="Sample size" value={number(drift.sample_size)} hint={Number.isFinite(drift.min_samples)?`Minimum ${number(drift.min_samples)} records`:'Measured replay records'}/><Stat label="Drift status" value={psiStatus(drift.status)} hint="Relative to training reference"/></div>
 <section className="panel">
  <div className="panelhead"><div><div className="eyebrow">POPULATION STABILITY INDEX</div><h2>Feature & prediction drift</h2></div><button className="ghost" onClick={refresh} disabled={busy||!health}>{busy?'Refreshing…':'Refresh monitoring'}</button></div>
  {error&&<p role="alert" className="error">{error}</p>}
  {!monitor?<div className="stream-note">Monitoring data unavailable. Refresh to obtain current measurements.</div>:!ready?<div className="stream-note">Insufficient sample for reliable PSI; replay at least {number(drift.min_samples)} records. A missing value is not evidence of source stability.</div>:<div className="stream-note">PSI compares observed replay distributions with the training reference. The replay includes intentionally enriched fraud cases, so PSI may reflect sample selection as well as source distribution differences. Visual alerts are heuristics, not proof that fraud detection quality changed.</div>}
  <div className="tablewrap"><table aria-label="Feature and prediction PSI"><thead><tr><th>Distribution</th><th>PSI</th><th>Status</th></tr></thead><tbody><tr><th scope="row">Prediction score</th><td>{fixed(prediction.psi)}</td><td><span className={'badge '+psiClass(prediction.status)}>{psiStatus(prediction.status)}</span></td></tr>{features.map(f=><tr key={f.feature}><th scope="row">{f.feature}</th><td>{fixed(f.psi)}</td><td><span className={'badge '+psiClass(f.status)}>{psiStatus(f.status)}</span></td></tr>)}</tbody></table></div>
  <p className="muted">Reference: {drift.reference||'—'} · Current window: {number(drift.window_size)} records · Retained: {number(drift.retained_rows)} · History window: {number(drift.history_window_size)} records · Typical PSI interpretation: &lt;0.10 small, 0.10–0.25 moderate, ≥0.25 large. This is a heuristic distribution comparison; all values and statuses shown are computed by the API. {drift.replay_note||''}</p>
 </section>
 <section className="panel"><h2>Historical drift snapshots</h2><DriftHistory history={drift.history}/></section>
 <section className="panel"><div className="eyebrow">OBSERVED API TELEMETRY</div><h2>Performance and reliability</h2><p>Actual measured request latency and inference latency, throughput and errors for this replay session; not a global hosting SLA. Window: {number(perf.window_seconds)} seconds. {perf.scope||''}</p>{perf.possibly_truncated&&<div className="stream-note">Telemetry retention cap ({number(perf.sample_cap)} recent requests) reached. Counts, percentiles and rates describe the retained sample; throughput may undercount.</div>}<div className="stats"><Stat label="API p50 latency" value={Number.isFinite(perf.p50_ms)?fixed(perf.p50_ms,1)+' ms':'—'} hint="Median request duration"/><Stat label="API p95 latency" value={Number.isFinite(perf.p95_ms)?fixed(perf.p95_ms,1)+' ms':'—'} hint="95th percentile"/><Stat label="Throughput" value={Number.isFinite(perf.throughput_rps)?fixed(perf.throughput_rps,3)+' req/s':'—'} hint="Measured rolling window"/><Stat label="Error rate" value={pct(perf.error_rate)} hint={`${number(perf.errors)} errors / ${number(perf.requests)} requests`} tone={perf.errors>0?'red':undefined}/></div>
   <div className="confusion"><Stat label="Inference p50" value={Number.isFinite(perf.inference_p50_ms)?fixed(perf.inference_p50_ms,2)+' ms':'—'} hint="Model scoring latency"/><Stat label="Inference p95" value={Number.isFinite(perf.inference_p95_ms)?fixed(perf.inference_p95_ms,2)+' ms':'—'} hint="Model scoring latency"/><Stat label="Requests observed" value={number(perf.requests)} hint="Session telemetry"/><Stat label="Errors observed" value={number(perf.errors)} hint="Session telemetry"/></div>
   <p className="muted">Replay request throughput is not the underlying dataset transaction rate. Inference and HTTP latency have different measurement scopes. Missing samples are shown as unavailable. Inference latency samples: {number(perf.inferences)}.</p></section>
 </>
}

export function RealDashboard({api,SecurityScene,Stat,Chart,riskScore,onMode}){
 const [state,setState]=useState({health:null,metrics:null,rows:[],monitor:null}),[running,setRunning]=useState(false),[view,setView]=useState('overview'),[error,setError]=useState(''),[monitorError,setMonitorError]=useState(''),[status,setStatus]=useState('Connecting'),[busy,setBusy]=useState(false),[filter,setFilter]=useState('all'),[page,setPage]=useState(0),[selected,setSelected]=useState(null);
 const lock=useRef(false),streamEnabled=useRef(false),alive=useRef(true);
 const {health,metrics,rows,monitor}=state;const {replay}=monitor||{};const remaining=replay?.remaining;const exhausted=Number.isFinite(remaining)&&remaining===0;
 const pause=()=>{streamEnabled.current=false;if(alive.current)setRunning(false)};
 const safelySet=(fn)=>{if(alive.current)fn()};
 const navigate=id=>{pause();setView(id);setSelected(null);setFilter('all');setPage(0)};
 const changeMode=()=>{pause();onMode('legacy')};
 const fetchMonitor=async()=>{try{const result=await api('real/monitoring');safelySet(()=>{setState(s=>({...s,monitor:result}));setMonitorError('')});return result}catch(e){safelySet(()=>{setState(s=>({...s,monitor:null}));setMonitorError(e.message)});return null}};
 const retry=async()=>{
  if(lock.current)return;lock.current=true;pause();safelySet(()=>{setBusy(true);setStatus('Connecting');setError('');setMonitorError('');setState(s=>({...s,health:null}))});
  try{
   const h=await api('health');if(h.status!=='ready')throw new Error('Database not ready; please retry.');
   const [m,r]=await Promise.all([api('real/metrics'),api('real/transactions')]);
   if(!m||!m.winner||!Array.isArray(r))throw new Error('Historical replay data is unavailable; please retry.');
   safelySet(()=>{setState(s=>({...s,health:h,metrics:m,rows:r}));setSelected(null);setPage(0);setStatus('Ready')});
   await fetchMonitor()
  }catch(e){pause();safelySet(()=>{setError(e.message);setStatus('Offline');setState(s=>({...s,health:null}))})}finally{lock.current=false;safelySet(()=>setBusy(false))}
 };
 useEffect(()=>{alive.current=true;retry();return()=>{alive.current=false;streamEnabled.current=false}},[]);
 useEffect(()=>{if(selected){const el=document.getElementById('transaction-detail');el?.focus();el?.scrollIntoView?.({block:'nearest',behavior:window.matchMedia?.('(prefers-reduced-motion: reduce)').matches?'auto':'smooth'})}},[selected]);
 const refresh=async()=>{if(lock.current||!health)return;lock.current=true;setBusy(true);try{await fetchMonitor()}finally{lock.current=false;safelySet(()=>setBusy(false))}};
 const replayBatch=async(count=1)=>{
  if(lock.current||!health||exhausted||!alive.current)return;
  lock.current=true;setBusy(true);setError('');
  try{
   const generated=await api('real/replay',{method:'POST',body:JSON.stringify({count})});
   if(!Array.isArray(generated))throw new Error('Invalid replay response; please retry.');
   if(generated.length===0)pause();
   const r=await api('real/transactions');
   if(!Array.isArray(r))throw new Error('Invalid replay ledger; please retry.');
   safelySet(()=>{setState(s=>({...s,rows:r}));setStatus('Ready')});
   const updated=await fetchMonitor();
   if(updated?.replay?.remaining===0)pause();
  }catch(e){pause();safelySet(()=>{setError(e.message);setStatus('Offline');setState(s=>({...s,health:null}))})}finally{lock.current=false;safelySet(()=>setBusy(false))}
 };
 const toggle=()=>{if(!health||exhausted)return;if(streamEnabled.current){pause();return}streamEnabled.current=true;setRunning(true)};
 useEffect(()=>{if(!running||!health||exhausted||view!=='overview')return;let active=true;const timer=setInterval(()=>{if(active&&streamEnabled.current)replayBatch(1)},REPLAY_INTERVAL_MS);return()=>{active=false;clearInterval(timer)}},[running,health,exhausted,view]);
 // Visiting monitoring refreshes without running hidden writes.
 useEffect(()=>{if(view==='monitoring'&&health&&!lock.current)refresh()},[view,health]);
 const reset=async()=>{if(lock.current||!health)return;pause();lock.current=true;setBusy(true);try{await api('real/transactions',{method:'DELETE'});safelySet(()=>{setState(s=>({...s,rows:[],monitor:null}));setSelected(null);setPage(0);setError('');setStatus('Ready')});await fetchMonitor()}catch(e){safelySet(()=>{setError(e.message);setStatus('Offline');setState(s=>({...s,health:null}))})}finally{lock.current=false;safelySet(()=>setBusy(false))}};
 const alerts=rows.filter(r=>r.alert);
 const visible=view==='alerts'?alerts:rows.filter(r=>filter==='all'||filter==='alerts'&&r.alert||filter==='fp'&&hasActual(r)&&r.alert&&!isFraud(r)||filter==='fn'&&hasActual(r)&&!r.alert&&isFraud(r)||filter==='fraud'&&isFraud(r)||filter==='legit'&&hasActual(r)&&!isFraud(r));
 const pageCount=Math.max(1,Math.ceil(visible.length/PAGE_SIZE)),currentPage=Math.min(page,pageCount-1),start=currentPage*PAGE_SIZE;
 useEffect(()=>{if(page!==currentPage)setPage(currentPage)},[page,currentPage]);
 const chosen=metrics?.models?.[metrics?.winner];
 const available=!!metrics;
 const title={overview:'Historical fraud replay',alerts:'Flagged transactions',model:'Model evaluation',monitoring:'Live replay monitoring'}[view];
 return <div className="shell"><aside><Brand/><div className="mode-selector"><span>DATA MODE</span><button className="ghost mode-switch" onClick={changeMode}>Legacy synthetic demo →</button><small>ULB historical replay active</small></div><div className="navlabel">WORKSPACE</div>{[['overview','▦','Overview'],['alerts','⚠','Suspicious alerts'],['model','⌁','Model evaluation'],['monitoring','◉','Monitoring']].map(([id,icon,label])=><button key={id} className={'nav '+(view===id?'active':'')} onClick={()=>navigate(id)}>{icon}<span>{label}</span>{id==='alerts'&&alerts.length>0&&<b>{alerts.length}</b>}</button>)}<div className="sidebottom"><span className="dot"/> HISTORICAL ULB REPLAY<br/><small>Rajdeep Nayak · AI engineering portfolio</small></div></aside>
 <main><header className="spatial-hero"><div className="hero-copy"><div className="eyebrow">FRAUD MONITORING / {view.toUpperCase()}</div><h1>{title}</h1><p>Real historical anonymized ULB data · current model predictions · measured drift and API telemetry</p></div><SecurityScene/><div className="connection" role="status"><span className={'dot '+(health?'':'off')}/>{status}<small>{health?.database||(status==='Offline'?'Service unavailable':'Database connecting')}</small>{!health&&<button className="ghost retry" disabled={busy} onClick={retry}>{busy?'Connecting…':'Retry connection'}</button>}</div></header>
 <div className="notice">REPLAY ONLY <span>Historical anonymized ULB dataset, not a live bank feed. Replay is fraud-enriched and not a representative production sample. Model outputs are simulated review signals only. No money is moved, blocked or authorized. Amount uses dataset units; scores are uncalibrated.</span></div>{error&&<div role="alert" className="error">{error}</div>}
 {view==='model'?<ModelEvaluation metrics={metrics} Stat={Stat}/>:view==='monitoring'?<Monitoring monitor={monitor} Stat={Stat} refresh={refresh} busy={busy} health={health} error={monitorError}/>:<>
 <div className="stats"><Stat label="Replay processed" value={number(replay?.processed)} hint={Number.isFinite(replay?.total)?`of ${number(replay.total)} held-out records`:'Bounded historical replay'}/><Stat label="Flagged rows" value={available?number(alerts.length):'—'} hint="Retained session ledger" tone="red"/><Stat label="Actual fraud rows" value={available?number(rows.filter(isFraud).length):'—'} hint="Known historical class · retained ledger"/><Stat label="Average model score" value={rows.length?pct(rows.reduce((s,r)=>s+(Number.isFinite(r.score)?r.score:0),0)/rows.length):'—'} hint="Retained replay scores"/></div>
 {view==='overview'&&<>
 <section className="panel simulator"><div><div className="eyebrow">HELD-OUT DATA REPLAY</div><h2>Historical transaction stream</h2><p>Score the next historical test record every {REPLAY_INTERVAL_MS/1000} seconds or replay 8 records at a time. Each request invokes the deployed model; original source time and labels are preserved.</p><small className="muted">Remaining records: {number(remaining)} · replay fraud labels included: {number(metrics?.replay?.frauds)}</small><p className="muted">{metrics?.replay?.selection||'Replay selection metadata unavailable.'}</p></div><div className="controls"><button disabled={!health||exhausted} className={running?'danger':'primary'} onClick={toggle}>{running?'Ⅱ Pause':'▶ Start replay'}</button><button className="ghost" onClick={()=>replayBatch(8)} disabled={busy||!health||exhausted}>+ Replay 8</button><button className="ghost" onClick={reset} disabled={busy||!health}>Clear replay session</button></div></section>
 {exhausted&&<div className="stream-note" role="status">Replay complete. Clear this session to begin again; no historical data is generated or substituted.</div>}
 {monitorError&&<div className="error" role="status">Monitoring unavailable: {monitorError}</div>}
 <div className="mid"><section className="panel"><div className="panelhead"><div><div className="eyebrow">LAST 30 SCORED RECORDS</div><h2>Risk score timeline</h2></div><span className={'badge '+(running?'low':'review')}>{running?'● Replaying':'Paused'}</span></div><Chart rows={rows} threshold={metrics?.threshold} emptyText="Start historical replay to see model scores update."/><div className="legend"><i/> Not flagged <i className="redbg"/> Flagged · threshold {pct(metrics?.threshold)}</div></section>
 <section className="panel"><div className="eyebrow">DEPLOYED MODEL</div><h2>{modelName(metrics?.winner)}</h2><div className="bigmetric">{fixed(chosen?.test?.pr_auc)}<small> Test PR-AUC</small></div><div className="minimetrics"><div>ROC-AUC <b>{fixed(chosen?.test?.roc_auc)}</b></div><div>Precision <b>{pct(chosen?.test?.precision)}</b></div><div>Recall <b>{pct(chosen?.test?.recall)}</b></div><div>F1-score <b>{pct(chosen?.test?.f1)}</b></div></div><button className="ghost" onClick={()=>navigate('model')}>View model comparison →</button></section></div>
 <section className="panel monitor-preview"><div className="panelhead"><div><div className="eyebrow">MONITORING · CURRENT SESSION</div><h2>Observed drift & API performance</h2></div><button className="ghost" onClick={()=>navigate('monitoring')}>Open monitoring →</button></div><div className="confusion"><Stat label="Prediction PSI" value={fixed(monitor?.drift?.prediction?.psi)} hint={psiStatus(monitor?.drift?.prediction?.status)}/><Stat label="Drift sample" value={number(monitor?.drift?.sample_size)} hint="Replay reference comparison"/><Stat label="API p95" value={Number.isFinite(monitor?.performance?.p95_ms)?fixed(monitor.performance.p95_ms,1)+' ms':'—'} hint="Rolling request latency"/><Stat label="Error rate" value={pct(monitor?.performance?.error_rate)} hint="Session request errors"/></div></section>
 <section className="panel alertpanel" aria-live="polite"><div className="panelhead"><div><div className="eyebrow">RISK WATCH</div><h2>Latest flagged record</h2></div><span className="badge high">{number(alerts.length)} flagged</span></div>{alerts.length?<div className="alertrow"><span className="alerticon">!</span><div><b>{alerts[0].id}</b><p>Amount {number(alerts[0].amount,2)} · Score {riskScore(alerts[0],metrics?.threshold)} · Actual {actualLabel(alerts[0])}</p></div><button className="ghost" onClick={()=>setSelected(alerts[0])}>Review alert →</button></div>:<p>No retained replay record has been flagged yet.</p>}</section>
 </>}
 <section className="panel"><div className="panelhead"><div><div className="eyebrow">SESSION LEDGER</div><h2>{view==='alerts'?'Flagged transactions':'Recent historical records'}</h2><p>Rows show historical class alongside the model's current prediction.</p></div>{view==='overview'?<label>Filter<select value={filter} onChange={e=>{setFilter(e.target.value);setPage(0);setSelected(null)}}><option value="all">All</option><option value="alerts">Flagged</option><option value="fp">False positives</option><option value="fn">False negatives</option><option value="fraud">Actual fraud</option><option value="legit">Actual legitimate</option></select></label>:<span className="badge high">Flagged only</span>}</div>
   <div className="tablewrap"><table aria-label="Historical replay ledger"><thead><tr><th>Record / source time</th><th>Amount (source units)</th><th>Model score</th><th>Predicted</th><th>Actual</th><th>Outcome</th><th>Details</th></tr></thead><tbody>{visible.slice(start,start+PAGE_SIZE).map(r=><tr key={r.id}><td><b>{r.id}</b><small className="time">{elapsed(r.source_time)} · row {number(r.source_index)}</small></td><td>{number(r.amount,2)}</td><td>{riskScore(r,metrics?.threshold)}</td><td><span className={'badge '+(r.alert?'high':'low')}>{alertsLabel(r)}</span></td><td>{actualLabel(r)}</td><td><span className={'badge '+toneFor(r)}>{outcome(r)}</span></td><td><button className="ghost" onClick={()=>setSelected(r)}>Explain →</button></td></tr>)}</tbody></table>{!visible.length&&<div className="empty">No matching historical records. Return to Overview to replay records.</div>}</div>
   <div className="pagination"><span role="status">Showing {visible.length?start+1:0}–{Math.min(start+PAGE_SIZE,visible.length)} of {visible.length} records</span><div><button className="ghost" disabled={currentPage===0} onClick={()=>setPage(currentPage-1)}>Previous</button><span>Page {currentPage+1} of {pageCount}</span><button className="ghost" disabled={currentPage>=pageCount-1} onClick={()=>setPage(currentPage+1)}>Next</button></div></div>
 </section>
 <Detail row={selected} close={()=>setSelected(null)} threshold={metrics?.threshold} riskScore={riskScore} metrics={metrics}/>
 </>}
 <footer>FraudShield AI · Rajdeep Nayak · Historical anonymized ULB replay · Production-style portfolio, not a banking decision system</footer></main></div>
}
