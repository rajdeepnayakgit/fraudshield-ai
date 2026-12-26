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
  w.eval(bundle);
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
