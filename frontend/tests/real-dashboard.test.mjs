/* All values below are fictional UI test fixtures, never production results. */
import test from 'node:test';
import assert from 'node:assert/strict';
import {JSDOM,VirtualConsole} from 'jsdom';
import fs from 'node:fs';
import path from 'node:path';
const index=fs.readFileSync('dist/index.html','utf8'),script=index.match(/src="(\/assets\/[^"]+\.js)"/)[1];
const bundle=fs.readFileSync(path.join('dist',script),'utf8');
const actualModel=(ap,roc,precision,recall,f1)=>({validation:{pr_auc:ap-.02},threshold:.26,test:{pr_auc:ap,roc_auc:roc,precision,recall,f1,confusion:{tn:75,fp:5,fn:7,tp:13}},test_curves:{pr:[[0,1],[.65,.72],[1,.2]],roc:[[0,0],[.25,.65],[1,1]]}});
const metrics={dataset:{name:'Fixture only',rows:2000,frauds:20,prevalence:.01,attribution:'Test attribution'},splits:{train:{rows:1000},validation:{rows:500},test:{rows:500}},winner:'xgboost',threshold:.26,models:{logistic_regression:actualModel(.2,.7,.3,.4,.34),random_forest:actualModel(.5,.8,.6,.7,.65),xgboost:actualModel(.66,.9,.72,.65,.68)},replay:{rows:100,frauds:5,selection:'Fixture replay · deliberately fraud enriched'},error_analysis:{examples:[{kind:'false_positive',source_index:99,time:7200,amount:7.55,actual:0,prediction:1,score:.4}],examples_note:'Fixture only error selection'}};
const mockRow=(i,actual,alert,score)=>({id:'ULB-fictional-'+i,source_index:200+i,source_time:7300+i,amount:97.12,actual,alert,score,level:alert?'high':'low',timestamp:'2026-01-01T12:00:00Z',inference_ms:1.42,explanations:[{feature:'V1',label:'V1',contribution:.12,direction:'raises'},{feature:'V2',label:'V2',contribution:-.05,direction:'lowers'}]});
const monitor=(processed=0,sufficient=false,remaining=100-processed)=>({replay:{processed,total:100,remaining},drift:{reference:'training',sample_size:processed,min_samples:50,status:sufficient?'warning':'insufficient_data',features:[{feature:'V1',psi:sufficient?.34:null,status:sufficient?'high':'insufficient_data'},{feature:'Amount',psi:sufficient?.11:null,status:sufficient?'warning':'insufficient_data'}],prediction:{feature:'prediction',psi:sufficient?.21:null,status:sufficient?'warning':'insufficient_data'},history:sufficient?[{timestamp:'2026-01-01T10:00:00Z',sample_size:50,prediction_psi:.12,max_feature_psi:.21},{timestamp:'2026-01-01T10:05:00Z',sample_size:58,prediction_psi:.21,max_feature_psi:.34}]:[]},performance:{requests:processed,errors:sufficient?2:0,error_rate:sufficient?.04:null,throughput_rps:sufficient?.2:null,p50_ms:sufficient?20:null,p95_ms:sufficient?74.56:null,inference_p50_ms:sufficient?1.12:null,inference_p95_ms:sufficient?3.23:null,window_seconds:300}});
const wait=async(fn,reason='state')=>{for(let i=0;i<120;i++){if(fn())return;await new Promise(r=>setTimeout(r,20))}throw new Error('Timed out waiting for '+reason)};
async function run(handler,verify){
 const errors=[], requests=[];const virtualConsole=new VirtualConsole();virtualConsole.on('jsdomError',e=>errors.push(String(e)));
 const dom=new JSDOM('<!doctype html><div id="root"></div>',{url:'https://fictional.test/',runScripts:'outside-only',virtualConsole,pretendToBeVisual:true});const w=dom.window;
 w.fetch=async(url,opts={})=>{requests.push({url,opts});let [ok,result]=await handler(url,opts);return{ok,json:async()=>result}};
 const ui={w,text:()=>w.document.body.textContent,button:str=>[...w.document.querySelectorAll('button')].find(b=>b.textContent.includes(str)),ledger:()=>w.document.querySelector('table[aria-label="Historical replay ledger"]'),requests};
 try{w.eval(bundle);await verify(ui);assert.deepEqual(errors,[]);assert.ok(requests.every(r=>/^[a-f0-9]{32}$/.test(r.opts.headers['X-Demo-Session'])))}finally{w.close()}
}
test('default historical replay uses real endpoints, scores data, filters outcomes and explains transaction',async()=>{
 let rows=[],processed=0;
 await run((url,opts)=>{
  if(url==='/api/health')return [true,{status:'ready',database:'PostgreSQL'}];
  if(url==='/api/real/metrics')return [true,metrics];
  if(url==='/api/real/monitoring')return[true,monitor(processed)];
  if(url==='/api/real/transactions'){if(opts.method==='DELETE'){rows=[];processed=0;return[true,{cleared:true}]}return[true,rows]}
  if(url==='/api/real/replay'){assert.equal(JSON.parse(opts.body).count,8);rows=[mockRow(4,0,true,.54),mockRow(3,1,false,.09),mockRow(2,1,true,.88),mockRow(1,0,false,.12)];processed+=rows.length;return[true,rows]}
  throw Error('Unexpected route '+url);
 },async({w,text,button,ledger,requests})=>{
  await wait(()=>button('Replay 8')&&!button('Replay 8').disabled,'ready real replay');
  assert.ok(text().includes('Historical fraud replay')&&text().includes('fraud-enriched')&&text().includes('not a live bank feed'));
  assert.ok(requests.some(r=>r.url==='/api/real/metrics'));assert.ok(!requests.some(r=>r.url==='/api/metrics'||r.url==='/api/simulate'));
  button('Replay 8').click();await wait(()=>ledger().querySelectorAll('tbody tr').length===4,'replay rows');
  await wait(()=>text().includes('96'),'remaining count update');
  assert.ok(ledger().textContent.includes('False positive'));assert.ok(ledger().textContent.includes('False negative'));assert.ok(ledger().textContent.includes('97.12'));assert.ok(!ledger().textContent.includes('₹'));
  let filter=[...w.document.querySelectorAll('select')].find(s=>s.options[0]?.value==='all');filter.value='fn';filter.dispatchEvent(new w.Event('change',{bubbles:true}));await wait(()=>ledger().querySelectorAll('tbody tr').length===1&&ledger().textContent.includes('False negative'),'FN filter');
  ledger().querySelector('button').click();await wait(()=>text().includes('Why this score?')&&text().includes('SHAP'),'explanation');assert.equal(w.document.querySelector('#transaction-detail h2').textContent,'ULB-fictional-3');assert.ok(w.document.querySelector('#transaction-detail').textContent.includes('Fraud'));
  button('Suspicious alerts').click();await wait(()=>ledger().querySelectorAll('tbody tr').length===2&&text().includes('Flagged only'),'flagged view');
  assert.ok(!ledger().textContent.includes('False negative'));
  button('Overview').click();await wait(()=>button('Clear replay session')&&!button('Clear replay session').disabled);
  button('Clear replay session').click();await wait(()=>ledger().querySelectorAll('tbody tr').length===0&&text().includes('Remaining records: 100'),'clear');
 })
});
test('all three measured model comparisons, curves, error analysis, and split metadata are rendered',async()=>{
 await run(url=>{
  if(url==='/api/health')return[true,{status:'ready',database:'PostgreSQL'}];
  if(url==='/api/real/metrics')return[true,metrics];
  if(url==='/api/real/transactions')return[true,[]];
  if(url==='/api/real/monitoring')return[true,monitor()];
  throw Error(url)
 },async({w,text,button})=>{
  await wait(()=>text().includes('0.660'),'winner AP');
  button('Model evaluation').click();await wait(()=>text().includes('Held-out error examples'),'model view');
  const table=w.document.querySelector('table[aria-label="Measured model benchmark"]');
  assert.ok(table.textContent.includes('Logistic Regression')&&table.textContent.includes('Random Forest')&&table.textContent.includes('XGBoost'));
  assert.ok(table.textContent.includes('Test F1-score')&&table.textContent.includes('Test PR-AUC')&&table.textContent.includes('0.660'));
  assert.equal(w.document.querySelectorAll('svg[aria-label*="Measured held-out"]').length,2);
  assert.equal(w.document.querySelectorAll('svg[aria-label*="Measured held-out"] polyline').length,6);
  assert.ok(w.document.querySelector('table[aria-label="Holdout confusion matrix"]').textContent.includes('False positives'));
  assert.ok(text().includes('35.0%')&&text().includes('1,000')&&text().includes('Fixture only error selection'));
  assert.ok(w.document.querySelector('table[aria-label="Held-out classification error examples"]').textContent.includes('99'));
 })
});
test('monitoring renders actual PSI and observed latency, not false zeros for insufficient samples',async()=>{
 let enough=false;
 await run(url=>{
  if(url==='/api/health')return[true,{status:'ready',database:'PostgreSQL'}];
  if(url==='/api/real/metrics')return[true,metrics];
  if(url==='/api/real/transactions')return[true,[]];
  if(url==='/api/real/monitoring')return[true,monitor(enough?58:0,enough)];
  throw Error(url)
 },async({w,text,button})=>{
  await wait(()=>button('Replay 8')&&!button('Replay 8').disabled);
  button('Monitoring').click();await wait(()=>text().includes('Insufficient sample for reliable PSI'));
  const drift=w.document.querySelector('table[aria-label="Feature and prediction PSI"]');
  assert.ok(drift.textContent.includes('—'));assert.ok(drift.textContent.includes('insufficient data'));
  await wait(()=>!button('Refresh monitoring').disabled);
  enough=true;button('Refresh monitoring').click();await wait(()=>text().includes('74.6 ms')&&text().includes('0.340'),'measured monitoring');
  assert.ok(text().includes('4.0%')&&text().includes('0.200 req/s')&&text().includes('3.23 ms'));
  assert.ok(w.document.querySelector('table[aria-label="Drift snapshot history"]'));
  assert.ok(w.document.querySelector('svg[aria-label="Measured prediction PSI and maximum feature PSI snapshots"]'));
  assert.ok(text().includes('enriched fraud cases'));
 })
});
test('real replay pauses synchronously on monitoring/model navigation and stops at exhaustion',async()=>{
 let processed=0,resolveRequest;const rows=[];
 await run(async(url,opts)=>{
  if(url==='/api/health')return[true,{status:'ready',database:'PostgreSQL'}];
  if(url==='/api/real/metrics')return[true,metrics];
  if(url==='/api/real/transactions')return[true,rows];
  if(url==='/api/real/monitoring')return[true,monitor(processed,false,processed<2?2-processed:0)];
  if(url==='/api/real/replay'){
   assert.equal(JSON.parse(opts.body).count,1);processed++;
   await new Promise(resolve=>{resolveRequest=()=>{rows.unshift(mockRow(processed,0,false,.03));resolve()}});
   return[true,[rows[0]]]
  }
  throw Error(url)
 },async({w,text,button})=>{
  await wait(()=>button('Start replay')&&!button('Start replay').disabled&&!button('Replay 8').disabled);
  let idx=0;const timers=new Map();w.setInterval=(cb,ms)=>{assert.equal(ms,4000);timers.set(++idx,cb);return idx};w.clearInterval=id=>timers.delete(id);
  button('Start replay').click();await wait(()=>timers.size===1);
  const oldTick=[...timers.values()][0];oldTick();await wait(()=>processed===1&&!!resolveRequest);
  button('Monitoring').click();oldTick();await wait(()=>timers.size===0&&text().includes('Replay paused'));
  resolveRequest();await wait(()=>button('Refresh monitoring')&&!button('Refresh monitoring').disabled);
  oldTick();assert.equal(processed,1);
  button('Overview').click();await wait(()=>button('Start replay')&&!button('Start replay').disabled);
  button('Start replay').click();await wait(()=>timers.size===1);
  oldTick();assert.equal(processed,1);
  const nextTick=[...timers.values()][0];nextTick();await wait(()=>processed===2);resolveRequest();
  await wait(()=>text().includes('Replay complete')&&timers.size===0);
  assert.ok(button('Start replay').disabled);assert.equal(processed,2);
 })
});
test('automatic replay stays below the 60-request rolling minute limit including startup',async()=>{
 let processed=0;
 await run(url=>{
  if(url==='/api/health')return [true,{status:'ready',database:'SQLite preview'}];
  if(url==='/api/real/metrics')return [true,metrics];
  if(url==='/api/real/transactions')return [true,[]];
  if(url==='/api/real/monitoring')return [true,monitor(processed)];
  if(url==='/api/real/replay')return [true,[mockRow(++processed,0,false,.03)]];
  throw Error(url);
 },async({w,button,requests,text})=>{
  await wait(()=>button('Replay 8')&&!button('Replay 8').disabled);
  let tick,interval;
  w.setInterval=(callback,ms)=>{tick=callback;interval=ms;return 1};
  w.clearInterval=()=>{};
  button('Start replay').click();
  await wait(()=>tick);
  assert.ok(text().includes('every '+interval/1000+' seconds'));
  const startup=requests.length;
  tick();
  await wait(()=>processed===1&&!button('Replay 8').disabled);
  const perTick=requests.length-startup;
  assert.ok(perTick>0);
  assert.ok(startup+Math.floor(60000/interval)*perTick<60);
  assert.ok((Math.floor(60000/interval)+1)*perTick<60);
 });
});
test('real API failure shows explicit retry; legacy mode is opt-in, not silent synthetic fallback',async()=>{
 let available=false,legacyRows=[];
 await run((url,opts)=>{
  if(url==='/api/health')return[true,{status:'ready',database:'PostgreSQL'}];
  if(url==='/api/real/metrics')return available?[true,metrics]:[false,{detail:'Real artifact unavailable'}];
  if(url==='/api/real/transactions')return[true,[]];
  if(url==='/api/real/monitoring')return[true,monitor()];
  if(url==='/api/metrics')return[true,{xgboost:{roc_auc:.7}}];
  if(url==='/api/transactions')return[true,legacyRows];
  throw Error(url)
 },async({text,button,requests})=>{
  await wait(()=>text().includes('Real artifact unavailable'));
  assert.ok(button('Replay 8').disabled);assert.ok(!requests.some(x=>x.url==='/api/metrics'));available=true;
  button('Retry connection').click();await wait(()=>!button('Replay 8').disabled);
  button('Legacy synthetic demo').click();await wait(()=>text().includes('SYNTHETIC SANDBOX'));
  assert.ok(requests.some(x=>x.url==='/api/metrics'));assert.ok(!text().includes('Historical fraud replay'));
  button('ULB real-data replay').click();await wait(()=>text().includes('Historical fraud replay'));assert.ok(!text().includes('SYNTHETIC SANDBOX'));
 })
})

test('renders actual generated artifact metadata with its validation-selected winner and caveat',async()=>{
 const actual=JSON.parse(fs.readFileSync('../backend/artifacts/real_metrics.json','utf8'));
 await run(url=>{
  if(url==='/api/health')return[true,{status:'ready',database:'PostgreSQL'}];
  if(url==='/api/real/metrics')return[true,actual];
  if(url==='/api/real/transactions')return[true,[]];
  if(url==='/api/real/monitoring')return[true,monitor()];
  throw Error(url)
 },async({text,button,w})=>{
  await wait(()=>text().includes('XGBoost')&&text().includes('Fraud-enriched demonstration sample'));
  button('Model evaluation').click();await wait(()=>text().includes('Held-out error examples'));
  const matrix=w.document.querySelector('table[aria-label="Holdout confusion matrix"]');
  assert.ok(text().includes('2,84,807'));assert.ok(text().includes(actual.models[actual.winner].test.pr_auc.toFixed(3)));
  assert.ok(matrix.textContent.includes(actual.models[actual.winner].test.confusion.fn.toLocaleString('en-IN')));
  assert.ok(text().includes('ULB Machine Learning Group / Worldline'));
  assert.ok(text().includes('Open Database License'));
  assert.ok(text().includes('0.0105%'), 'nonzero false-positive rate is not rounded to 0%');
  assert.ok(text().includes((actual.models.logistic_regression.threshold*100).toFixed(6)+'%'), 'near-one validation threshold retains precision');
 });
});

test('failed monitoring does not display stale measurements or disable replay using stale exhausted data',async()=>{
 let unavailable=false, processed=100;
 await run(url=>{
  if(url==='/api/health')return[true,{status:'ready',database:'SQLite preview'}];
  if(url==='/api/real/metrics')return[true,metrics];
  if(url==='/api/real/transactions')return[true,[]];
  if(url==='/api/real/monitoring')return unavailable?[false,{detail:'Monitoring unavailable'}]:[true,monitor(processed,true)];
  throw Error(url);
 },async({text,button})=>{
  await wait(()=>text().includes('Replay complete')&&button('Replay 8').disabled);
  button('Monitoring').click();await wait(()=>text().includes('74.6 ms')&&button('Refresh monitoring')&&!button('Refresh monitoring').disabled);
  unavailable=true;processed=0;button('Refresh monitoring').click();
  await wait(()=>text().includes('Monitoring unavailable')&&!button('Refresh monitoring').disabled);
  assert.ok(!text().includes('74.6 ms'),'do not display previous successful latency as current');
  button('Overview').click();await wait(()=>button('Replay 8'));
  assert.ok(!text().includes('Replay complete'),'outdated completion cannot be authoritative');
  assert.ok(!button('Replay 8').disabled,'replay may be attempted when cursor status is unknown');
 });
});
