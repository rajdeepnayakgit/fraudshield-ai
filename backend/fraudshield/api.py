"""Anonymized historical replay and legacy synthetic scoring. No payment or personal data endpoints."""
import os, re, time, uuid, threading, secrets
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone, timedelta
from pathlib import Path
from urllib.parse import urlsplit
from fastapi import FastAPI, Request, HTTPException, Header, Depends
from fastapi.responses import JSONResponse, FileResponse, RedirectResponse
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from pydantic import BaseModel, Field, ConfigDict
from .model import Detector, synthetic, FEATURES
from .store import Store
from .real_api import configure_real_routes, REPLAY_METHODS
from starlette.concurrency import run_in_threadpool
# Old browser-cached HTML can reference a Vite entry from a previous deployment.
# Recover only known-shaped top-level entry bundles. Never redirect arbitrary
# missing assets, API paths or user-supplied URLs.
ENTRY_BUNDLE = re.compile(r'index-[A-Za-z0-9_-]{8,64}\.(js|css)\Z')
class RecoverableAssets(StaticFiles):
    def __init__(self, dist):
        super().__init__(directory=dist/'assets')
        self.entries={}
        try:
            html=(dist/'index.html').read_text(encoding='utf-8')
            for filename in re.findall(r'(?:src|href)=["\']/assets/(index-[A-Za-z0-9_-]{8,64}\.(?:js|css))["\']',html):
                if (dist/'assets'/filename).is_file():self.entries[filename.rsplit('.',1)[1]]=filename
        except OSError:
            pass
    async def get_response(self,path,scope):
        try:
            return await super().get_response(path,scope)
        except StarletteHTTPException as exc:
            match=ENTRY_BUNDLE.fullmatch(path)
            if exc.status_code!=404 or not match:raise
            current=self.entries.get(match.group(1))
            if not current or current==path:raise
            return RedirectResponse('/assets/'+current,status_code=307,headers={'Cache-Control':'no-store'})
class Batch(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    count:int=Field(default=1,ge=1,le=12)
    scenario:str=Field(default='mixed',pattern='^(mixed|typical|stress)$')
class Limit:
    def __init__(self): self.data=defaultdict(deque); self.lock=threading.Lock()
    def allows(self,key,limit=60):
        with self.lock:
            now=time.monotonic()
            if len(self.data)>3000:
                self.data={k:v for k,v in self.data.items() if v and v[-1]>now-60}
                self.data=defaultdict(deque,self.data)
                if len(self.data)>3000 and key not in self.data: return False
            q=self.data[key]
            while q and q[0]<now-60: q.popleft()
            if len(q)>=limit:return False
            q.append(now); return True
def create_app(store=None,detector=None,real_detector=None):
    limits=Limit()
    @asynccontextmanager
    async def lifespan(app):
        app.state.store=store or Store()
        app.state.detector=detector or Detector()
        yield
    app=FastAPI(title='FraudShield AI',version='1.1.0',lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        # Do not echo arbitrary user-supplied fields back to the browser.
        return JSONResponse({'detail':'Invalid request fields or demo session'},422)
    def protect(response,path):
        for k,v in {'Content-Security-Policy':"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'self'; form-action 'self'",'X-Content-Type-Options':'nosniff','X-Frame-Options':'DENY','Referrer-Policy':'no-referrer','Permissions-Policy':'camera=(), microphone=(), geolocation=()','Cross-Origin-Resource-Policy':'same-origin'}.items():
            response.headers[k]=v
        if path.startswith('/api'):response.headers['Cache-Control']='no-store'
        return response
    @app.middleware('http')
    async def guard(request,call_next):
        path=request.url.path
        if path.startswith('/api'):
            ip=request.client.host if request.client else 'unknown'
            # Use observed peer; never trust client-controlled forwarded headers.
            if not limits.allows(ip): return protect(JSONResponse({'detail':'Demo rate limit reached. Try in a minute.'},429),path)
            if request.method in ('POST','DELETE'):
                origin=request.headers.get('origin')
                try:
                    parsed=urlsplit(origin) if origin else None
                    denied=parsed and (parsed.scheme not in ('http','https') or parsed.netloc.lower()!=request.headers.get('host','').lower() or parsed.path not in ('','/') or parsed.query or parsed.fragment)
                except ValueError: denied=True
                if denied or request.headers.get('sec-fetch-site')=='cross-site':return protect(JSONResponse({'detail':'Cross-origin write denied'},403),path)
                if request.method=='POST':
                    if request.headers.get('content-type','').split(';')[0] != 'application/json':return protect(JSONResponse({'detail':'JSON required'},415),path)
                    size=request.headers.get('content-length')
                    if size and (not size.isdigit() or int(size)>4096):return protect(JSONResponse({'detail':'Request too large'},413),path)
                    # Cap both declared and chunked body; replay bounded body to FastAPI.
                    chunks=[]; total=0
                    async for chunk in request.stream():
                        total+=len(chunk)
                        if total>4096:return protect(JSONResponse({'detail':'Request too large'},413),path)
                        chunks.append(chunk)
                    request._body=b''.join(chunks)
        try: response=await call_next(request)
        except Exception: response=JSONResponse({'detail':'Service temporarily unavailable'},503)
        return protect(response,path)
    def session(x_demo_session:str=Header(...)):
        if not re.fullmatch(r'[0-9a-f]{32}',x_demo_session): raise HTTPException(400,'Invalid demo session')
        return x_demo_session
    @app.get('/api/health')
    def health():
        mode=app.state.store.mode
        try:
            if not app.state.store.ping(): raise RuntimeError('Database not ready')
        except Exception:
            return JSONResponse({'status':'unavailable','database':mode,'synthetic_only':False,'historical_replay_only':True,
                                 'detail':'Database temporarily unavailable. Please retry.'},503)
        return {'status':'ready','database':mode,'synthetic_only':False,'historical_replay_only':True,'version':'1.1.0'}
    @app.get('/api/metrics')
    def metrics(): return app.state.detector.metrics
    @app.get('/api/transactions')
    def rows(s=Depends(session)): return app.state.store.rows(s)
    @app.post('/api/simulate')
    def simulate(body:Batch,s=Depends(session)):
        seed=secrets.randbits(32)
        # Stress scenario intentionally raises features, but model still decides.
        frame,y=synthetic(12 if body.scenario=='mixed' else 72, seed)
        if body.scenario=='typical': ids=frame['amount'].sort_values().index[:body.count]
        elif body.scenario=='stress': ids=(frame['transactions_last_hour']+frame['failed_attempts']+frame['new_device']*2+frame['amount']/500).sort_values(ascending=False).index[:body.count]
        else:ids=range(body.count)
        items=[]
        last_timestamp=None
        for i in ids:
            f={k:float(frame.iloc[i][k]) for k in FEATURES}
            f['amount']=round(f['amount'],2); f['merchant_risk']=round(f['merchant_risk'],3); f['distance_km']=round(f['distance_km'],1)
            pred=app.state.detector.predict(f)
            timestamp=datetime.now(timezone.utc)
            if last_timestamp is not None:
                timestamp=max(timestamp,last_timestamp+timedelta(microseconds=1))
            last_timestamp=timestamp
            items.append({'id':'TX-'+uuid.uuid4().hex[:16],'timestamp':timestamp.isoformat(timespec='microseconds'),'scenario':body.scenario,'features':f,**pred})
        app.state.store.add(s,items)
        return items
    @app.delete('/api/transactions')
    def reset(s=Depends(session)):
        app.state.store.reset(s); return {'cleared':True}
    configure_real_routes(app,session,real_detector)
    @app.middleware('http')
    async def record_performance(request,call_next):
        started=time.perf_counter()
        response=await call_next(request)
        key=request.headers.get('x-demo-session','')
        # Only relevant demo requests with a valid token are recorded. Never
        # log payloads; avoid writes on denied cross-origin activity, and skip
        # the monitoring poll itself so it cannot inflate its own throughput.
        if (request.method,request.url.path) in REPLAY_METHODS and re.fullmatch(r'[0-9a-f]{32}',key) and response.status_code not in (403,429):
            elapsed=(time.perf_counter()-started)*1000
            try:
                await run_in_threadpool(app.state.store.real_record_request,key,response.status_code,elapsed)
            except Exception:
                # Best-effort monitoring must not turn a successfully committed
                # prediction batch into an error that encourages duplicate retry.
                pass
        return response
    dist=Path(os.getenv('FRAUD_FRONTEND_DIR',Path(__file__).resolve().parents[2]/'frontend'/'dist'))
    if dist.is_dir():
        app.mount('/assets',RecoverableAssets(dist),name='assets')
        @app.get('/')
        def home():return FileResponse(dist/'index.html',headers={'Cache-Control':'no-store, max-age=0','CDN-Cache-Control':'no-store','Vercel-CDN-Cache-Control':'no-store'})
    return app
app=create_app()
