import test from 'node:test';
import assert from 'node:assert/strict';
import { JSDOM, VirtualConsole } from 'jsdom';
import fs from 'node:fs';
import path from 'node:path';
const metrics=JSON.parse(fs.readFileSync('../backend/artifacts/metrics.json','utf8'));
const index=fs.readFileSync('dist/index.html','utf8');const script=index.match(/src="(\/assets\/[^"]+\.js)"/)[1];
const bundle=fs.readFileSync(path.join('dist',script),'utf8');
const fixture={id:'TX-fictional-001',timestamp:'2026-01-01T12:00:00Z',scenario:'stress',score:.7,alert:true,level:'high',features:{amount:123, hour:12,account_age_days:30,transactions_last_hour:4,failed_attempts:0,new_device:1,international:0,merchant_risk:.2,distance_km:4},explanations:[{feature:'amount',label:'Amount',value:123,contribution:.25,direction:'raises'}]};
async function waitFor(fn){for(let i=0;i<100;i++){if(fn())return;await new Promise(r=>setTimeout(r,20))}throw new Error('Dashboard expected state did not render')}
test('production React bundle mounts, submits simulation, filters, explains, toggles metrics and clears demo',async()=>{
 let rows=[], requests=[], errors=[];
 const console=new VirtualConsole();console.on('jsdomError',e=>errors.push(String(e)));
 const dom=new JSDOM('<!doctype html><div id="root"></div>',{url:'https://fictional.local/',runScripts:'outside-only',virtualConsole:console,pretendToBeVisual:true});
 const {window:w}=dom;
 w.fetch=async(url,opts={})=>{
  requests.push({url,opts});let out={};if(url.endsWith('/health'))out={status:'ready',database:'PostgreSQL'};
  else if(url.endsWith('/metrics'))out=metrics;
  else if(url.endsWith('/simulate')){assert.equal(JSON.parse(opts.body).count,8);rows=[{...fixture,id:'TX-fictional-new-unflagged',timestamp:'2026-01-01T12:00:02Z',alert:false,level:'low'},{...fixture,id:'TX-fictional-new-alert',timestamp:'2026-01-01T12:00:01Z'},fixture];out=rows}
  else if(url.endsWith('/transactions')){if(opts.method==='DELETE'){rows=[];out={cleared:true}}else out=rows}
  else throw new Error('Unexpected route '+url);
  return {ok:true,json:async()=>out};
 };
 try{
  w.sessionStorage.setItem('fs-mode-v2','legacy');w.eval(bundle);
  const text=()=>w.document.body.textContent;
  const button=(str)=>[...w.document.querySelectorAll('button')].find(b=>b.textContent.includes(str));
  await waitFor(()=>text().includes('PostgreSQL')&&text().includes('Risk overview'));
  button('Batch 8').click();await waitFor(()=>text().includes('TX-fictional-001')&&text().includes('Latest suspicious alert'));
  assert.equal(w.document.querySelector('.alertrow b').textContent,'TX-fictional-new-alert');
  button('Review alert').click();await waitFor(()=>text().includes('Why this score?')&&text().includes('TreeSHAP'));
  assert.equal(w.document.querySelector('#transaction-detail h2').textContent,'TX-fictional-new-alert');
  button('Suspicious alerts').click();await waitFor(()=>text().includes('Flagged transactions'));
  button('Model evaluation').click();await waitFor(()=>text().includes('Confusion matrix')&&text().includes('0.860'));
  button('Overview').click();await waitFor(()=>text().includes('Risk overview'));
  button('Clear session').click();await waitFor(()=>text().includes('No matching transactions'));
  assert.ok(requests.every(r=>/^[a-f0-9]{32}$/.test(r.opts.headers['X-Demo-Session'])));
  assert.equal(errors.length,0,errors.join('\n'));
 }finally{w.close()}
});

async function mockDashboard(handler, verify){
 const errors=[];const console=new VirtualConsole();console.on('jsdomError',e=>errors.push(String(e)));
 const dom=new JSDOM('<!doctype html><div id="root"></div>',{url:'https://fictional.local/',runScripts:'outside-only',virtualConsole:console,pretendToBeVisual:true});
 const w=dom.window;
 w.fetch=async(url,opts={})=>{const [ok,out]=await handler(url,opts);return {ok,json:async()=>out}};
 const ui={w,text:()=>w.document.body.textContent,button:(str)=>[...w.document.querySelectorAll('button')].find(b=>b.textContent.includes(str)),rows:()=>[...w.document.querySelectorAll('tbody tr')]};
 try{w.sessionStorage.setItem('fs-mode-v2','legacy');w.eval(bundle);await verify(ui);assert.deepEqual(errors,[])}finally{w.close()}
}
test('database startup outage and simulation failure both support explicit retry',async()=>{
 let ready=false, ledgerFails=false, simulationFails=false, rows=[fixture];
 await mockDashboard((url,opts)=>{
  if(url.endsWith('/health'))return ready?[true,{status:'ready',database:'PostgreSQL'}]:[false,{detail:'Database temporarily unavailable. Please retry.'}];
  if(url.endsWith('/metrics'))return [true,metrics];
  if(url.endsWith('/simulate'))return simulationFails?[false,{detail:'Service temporarily unavailable'}]:[true,rows];
  if(url.endsWith('/transactions')){if(ledgerFails)return [false,{detail:'Ledger temporarily unavailable'}];if(opts.method==='DELETE'){rows=[];return [true,{cleared:true}]}return [true,rows]}
  throw new Error(url)
 },async({w,text,button})=>{
  await waitFor(()=>text().includes('Database temporarily unavailable'));
  assert.ok(button('Batch 8').disabled);assert.ok(w.document.querySelector('.connection .dot.off'));
  ready=true;ledgerFails=true;button('Retry connection').click();
  await waitFor(()=>text().includes('Ledger temporarily unavailable'));
  assert.ok(button('Batch 8').disabled);
  ledgerFails=false;button('Retry connection').click();
  await waitFor(()=>!button('Batch 8').disabled);assert.equal(w.document.querySelector('[role="alert"]'),null);
  assert.ok(!w.document.querySelector('.connection .dot.off'));assert.ok(text().includes('PostgreSQL'));
  simulationFails=true;button('Batch 8').click();
  await waitFor(()=>text().includes('Service temporarily unavailable'));
  assert.ok(button('Batch 8').disabled);assert.ok(w.document.querySelector('.connection .dot.off'));
  simulationFails=false;button('Retry connection').click();
  await waitFor(()=>!button('Batch 8').disabled);assert.equal(w.document.querySelector('[role="alert"]'),null);
  button('Clear session').click();await waitFor(()=>text().includes('Showing 0–0 of 0'));
  assert.ok(text().includes('Ready'));assert.equal(w.document.querySelector('[role="alert"]'),null);
 });
});
test('500-row ledger has accessible pages, alerts stay flagged, and filters reset page',async()=>{
 let rows=Array.from({length:500},(_,i)=>({...fixture,id:'TX-test-'+String(i).padStart(3,'0'),alert:i%2===0,level:i%2===0?'high':'low',score:i%2===0?.5:.1}));
 await mockDashboard((url,opts)=>{
  if(url.endsWith('/health'))return [true,{status:'ready',database:'PostgreSQL'}];
  if(url.endsWith('/metrics'))return [true,metrics];
  if(url.endsWith('/transactions')){if(opts.method==='DELETE'){rows=[];return [true,{cleared:true}]}return [true,rows]}
  throw new Error(url)
 },async({w,text,button,rows:table})=>{
  await waitFor(()=>text().includes('Showing 1–50 of 500'));
  assert.equal(table().length,50);assert.ok(button('Previous').disabled);
  for(let i=1;i<10;i++){button('Next').click();await waitFor(()=>text().includes('Page '+(i+1)+' of 10'))}
  assert.ok(table()[49].textContent.includes('TX-test-499'));assert.ok(button('Next').disabled);
  const filter=w.document.querySelector('select[aria-label="Filter"]')||[...w.document.querySelectorAll('select')].find(s=>s.options[0].value==='all');
  filter.value='low';filter.dispatchEvent(new w.Event('change',{bubbles:true}));
  await waitFor(()=>text().includes('Showing 1–50 of 250'));assert.ok(table().every(r=>r.textContent.includes('Low')));
  button('Suspicious alerts').click();await waitFor(()=>text().includes('Flagged transactions'));
  assert.ok(table().every(r=>r.textContent.includes('Suspicious')));assert.equal([...w.document.querySelectorAll('select')].filter(s=>s.options[0].value==='all').length,0);
  button('Next').click();await waitFor(()=>text().includes('Showing 51–100 of 250'));assert.ok(table().every(r=>r.textContent.includes('Suspicious')));
  button('Overview').click();await waitFor(()=>text().includes('Showing 1–50 of 500'));
  button('Clear session').click();await waitFor(()=>text().includes('Showing 0–0 of 0'));assert.ok(button('Next').disabled);
 });
});
test('boundary score display is consistent with stored flag and all nine input features are visible',async()=>{
 const low={...fixture,id:'TX-below-boundary',score:.25984773,alert:false,level:'review',features:{...fixture.features,merchant_risk:.812},explanations:[{feature:'merchant_risk',label:'Merchant risk',value:.812,contribution:.25,direction:'raises'}]};
 const high={...fixture,id:'TX-at-boundary',score:metrics.threshold,alert:true,level:'high'};
 await mockDashboard((url)=>{
  if(url.endsWith('/health'))return [true,{status:'ready',database:'PostgreSQL'}];
  if(url.endsWith('/metrics'))return [true,metrics];
  if(url.endsWith('/transactions'))return [true,[low,high]];
  throw new Error(url)
 },async({w,text,rows} )=>{
  await waitFor(()=>rows().length===2);
  assert.equal(rows()[0].cells[2].textContent,'<26.0%');assert.equal(rows()[1].cells[2].textContent,'26.0%');
  assert.ok([...w.document.querySelectorAll('svg rect title')].some(x=>x.textContent.includes('<26.0%')));
  rows()[0].querySelector('button').click();await waitFor(()=>text().includes('Why this score?'));
  assert.equal(w.document.querySelector('.detailscore strong').textContent,'<26.0%');
  assert.equal(w.document.querySelectorAll('.featuregrid>div').length,9);
  assert.ok([...w.document.querySelectorAll('.featuregrid>div')].some(x=>x.textContent.includes('merchant risk')&&x.textContent.includes('0.812')));
 });
});

test('spatial decorations remain outside the interaction tree and reduce motion',async()=>{
 const cssAsset=index.match(/href="(\/assets\/[^"]+\.css)"/)[1];
 const css=fs.readFileSync(path.join('dist',cssAsset),'utf8');
 assert.match(css,/perspective:620px/);
 assert.match(css,/transform-style:preserve-3d/);
 assert.match(css,/@media\(prefers-reduced-motion:reduce\)/);
 assert.match(css,/\.security-float\{animation:none!important\}/);
 await mockDashboard(url=>{
  if(url.endsWith('/health'))return [true,{status:'ready',database:'PostgreSQL'}];
  if(url.endsWith('/metrics'))return [true,metrics];
  if(url.endsWith('/transactions'))return [true,[fixture]];
  throw new Error(url);
 },async({w,text,rows})=>{
  await waitFor(()=>rows().length===1);
  const decoration=w.document.querySelector('.security-scene');
  assert.equal(decoration.getAttribute('aria-hidden'),'true');
  assert.equal(decoration.querySelectorAll('button,a,input,select,[tabindex]').length,0);
  let behavior;
  w.matchMedia=()=>({matches:true});
  w.HTMLElement.prototype.scrollIntoView=opts=>{behavior=opts.behavior};
  rows()[0].querySelector('button').click();
  await waitFor(()=>text().includes('Why this score?')&&behavior);
  assert.equal(behavior,'auto');
 });
});

test('model evaluation immediately pauses streaming from both entry points',async()=>{
 let count=0,rows=[],finishRequest=null;
 await mockDashboard(async(url,opts)=>{
  if(url.endsWith('/health'))return [true,{status:'ready',database:'PostgreSQL'}];
  if(url.endsWith('/metrics'))return [true,metrics];
  if(url.endsWith('/transactions'))return [true,rows];
  if(url.endsWith('/simulate')){
   assert.equal(JSON.parse(opts.body).count,1);
   count++;
   // Keep an already-started request in flight while changing views.
   await new Promise(resolve=>{finishRequest=()=>{rows=[{...fixture,id:'TX-in-flight'}];resolve()}});
   return [true,rows];
  }
  throw new Error(url)
 },async({w,text,button})=>{
  await waitFor(()=>button('Start stream')&&!button('Start stream').disabled);
  let nextTimer=0,active=new Map(),cancelled=[];
  w.setInterval=(cb,ms)=>{assert.equal(ms,3000);const id=++nextTimer;active.set(id,cb);return id};
  w.clearInterval=id=>{cancelled.push(id);active.delete(id)};
  button('Start stream').click();await waitFor(()=>active.size===1&&!!button('Pause'));
  const [firstId,firstTick]=[...active.entries()][0];
  // The user has one legitimate request already in progress.
  firstTick();await waitFor(()=>count===1&&!!finishRequest);
  button('Model evaluation').click();
  // Simulate a tick queued at the exact navigation boundary. It must be refused
  // before effect cleanup even if it were delivered by the browser.
  firstTick();
  await waitFor(()=>text().includes('Stream paused')&&cancelled.includes(firstId));
  assert.ok(text().includes('An already-started request may finish'));
  assert.equal(active.size,0);
  const complete=finishRequest;complete();
  await waitFor(()=>!w.document.querySelector('.connection .dot.off'));
  // A stale callback remains blocked even after the original request resolves.
  firstTick();await new Promise(resolve=>setTimeout(resolve,50));assert.equal(count,1);
  assert.equal(button('Pause'),undefined);
  button('Overview').click();await waitFor(()=>!!button('Start stream')&&text().includes('TX-in-flight'));
  assert.equal(active.size,0);
  // Resume only on explicit request. The holdout metrics button is a second entry point.
  button('Start stream').click();await waitFor(()=>active.size===1);
  const [secondId,secondTick]=[...active.entries()][0];
  // A callback belonging to the old timer cannot start a request after resuming.
  firstTick();assert.equal(count,1);
  button('View holdout metrics').click();
  secondTick();await waitFor(()=>text().includes('Stream paused')&&cancelled.includes(secondId));
  secondTick();assert.equal(count,1);assert.equal(active.size,0);
  button('Overview').click();await waitFor(()=>!!button('Start stream'));
  assert.equal(active.size,0);
 });
});
