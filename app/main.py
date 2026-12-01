"""AssetPulse local API, telemetry history and alert workflow."""
import csv, io, json, os, sqlite3, threading
from contextlib import contextmanager, asynccontextmanager
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field, ConfigDict
from .model import Predictor, ROOT, FEATURES, BOUNDS, TYPES, sensors
DB=Path(os.getenv('ASSETPULSE_DB',str(ROOT/'data'/'assetpulse.db')))
ARTIFACTS=Path(os.getenv('ASSETPULSE_ARTIFACTS',str(ROOT/'artifacts')))
PREDICTOR=None
LOCK=threading.RLock()

def now():return datetime.now(timezone.utc).isoformat()
@contextmanager
def db():
    DB.parent.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(DB,timeout=20); c.row_factory=sqlite3.Row; c.execute('PRAGMA foreign_keys=ON')
    try:
        c.executescript('''CREATE TABLE IF NOT EXISTS assets(id TEXT PRIMARY KEY,name TEXT NOT NULL,type TEXT NOT NULL,location TEXT NOT NULL,age REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS readings(id INTEGER PRIMARY KEY,asset_id TEXT NOT NULL REFERENCES assets(id),ts TEXT NOT NULL,source TEXT NOT NULL,features TEXT NOT NULL,risk REAL NOT NULL,status TEXT NOT NULL,anomaly INTEGER NOT NULL);
        CREATE INDEX IF NOT EXISTS reading_asset ON readings(asset_id,id DESC);
        CREATE TABLE IF NOT EXISTS alerts(id INTEGER PRIMARY KEY,reading_id INTEGER UNIQUE REFERENCES readings(id),asset_id TEXT NOT NULL REFERENCES assets(id),ts TEXT NOT NULL,severity TEXT NOT NULL,message TEXT NOT NULL,ack INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS work_orders(id INTEGER PRIMARY KEY,asset_id TEXT NOT NULL REFERENCES assets(id),created TEXT NOT NULL,title TEXT NOT NULL,priority TEXT NOT NULL,status TEXT NOT NULL DEFAULT 'open');''')
        yield c;c.commit()
    finally:c.close()

class Reading(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    temperature:float=Field(ge=10,le=150); vibration:float=Field(ge=0,le=30); pressure:float=Field(ge=0,le=20)
    rpm:float=Field(ge=0,le=6000); current:float=Field(ge=0,le=100); age_hours:float=Field(ge=0,le=100000); load:float=Field(ge=0,le=100)
class AssetReading(Reading):
    asset_id:str=Field(min_length=1,max_length=40)
class WorkOrder(BaseModel):
    asset_id:str=Field(min_length=1,max_length=40); title:str=Field(min_length=3,max_length=200); priority:str=Field(pattern='^(low|medium|high)$')
class ImportRequest(BaseModel):
    csv:str=Field(min_length=1,max_length=250000)

def check_asset(c,asset_id):
    a=c.execute('SELECT * FROM assets WHERE id=?',(asset_id,)).fetchone()
    if not a:raise HTTPException(404,'Asset not found')
    return a

def add_reading(c,asset_id,values,source,ts=None):
    check_asset(c,asset_id); result=PREDICTOR.predict(values,False); ts=ts or now()
    cur=c.execute('INSERT INTO readings(asset_id,ts,source,features,risk,status,anomaly) VALUES(?,?,?,?,?,?,?)',(asset_id,ts,source,json.dumps(values),result['risk'],result['status'],int(result['anomaly'])))
    # One unacknowledged alert per asset/severity avoids repeated alert storms.
    if result['status']!='normal' and not c.execute('SELECT 1 FROM alerts WHERE asset_id=? AND severity=? AND ack=0',(asset_id,result['status'])).fetchone():
        c.execute('INSERT INTO alerts(reading_id,asset_id,ts,severity,message) VALUES(?,?,?,?,?)',(cur.lastrowid,asset_id,ts,result['status'],f"{result['status'].title()} simulated model risk {result['risk']:.1%}"))
    return {'id':cur.lastrowid,'asset_id':asset_id,'ts':ts,'source':source,**values,**result}

def decode(r):
    d=dict(r);d.update(json.loads(d.pop('features')));d['anomaly']=bool(d['anomaly']);return d

def seed():
    rng=np.random.default_rng(7)
    with db() as c:
        if c.execute('SELECT COUNT(*) FROM assets').fetchone()[0]:return
        for i in range(12):
            aid=f'AP-{i+1:03d}'; typ=TYPES[i%4]; age=1800+i*650
            c.execute('INSERT INTO assets VALUES(?,?,?,?,?)',(aid,f'{typ} {i+1:02d}',typ,f'Line {i//4+1}',age))
            # Fifty historical samples per asset; deterministic demo telemetry.
            stress=np.clip(np.linspace(.12,.35+(i%5)*.65,50)+rng.normal(0,.16,50),0,4)
            rows=sensors(rng,50,age,stress).to_dict('records')
            for j,row in enumerate(rows):add_reading(c,aid,row,'simulated',(datetime.now(timezone.utc)-timedelta(minutes=(49-j)*30)).isoformat())
@asynccontextmanager
async def lifespan(app):
    global PREDICTOR
    PREDICTOR=Predictor(ARTIFACTS);seed();yield
api=FastAPI(title='AssetPulse AI API',version='1.0.0',lifespan=lifespan)
api.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost','127.0.0.1','testserver'])
@api.middleware('http')
async def local_origin(request:Request,call_next):
    if request.method not in ('GET','HEAD','OPTIONS'):
        origin=request.headers.get('origin')
        if origin and origin!=str(request.base_url).rstrip('/'):
            return JSONResponse({'detail':'Cross-origin mutation rejected'},status_code=403)
    return await call_next(request)


@api.get('/api/health')
def health():return {'status':'ready','model':PREDICTOR.metrics['selected'],'data':'synthetic demonstration'}
@api.get('/api/model')
def model():return PREDICTOR.metrics
@api.get('/api/assets')
def assets():
    with db() as c:
        rows=c.execute('SELECT a.*,r.id AS reading_id,r.ts,r.source,r.features,r.risk,r.status,r.anomaly FROM assets a LEFT JOIN readings r ON r.id=(SELECT id FROM readings WHERE asset_id=a.id ORDER BY id DESC LIMIT 1) ORDER BY a.id').fetchall()
        return [decode(r) if r['features'] else dict(r) for r in rows]
@api.get('/api/assets/{asset_id}/history')
def history(asset_id:str,limit:int=Query(60,ge=1,le=500)):
    with db() as c:check_asset(c,asset_id);return [decode(r) for r in reversed(c.execute('SELECT * FROM readings WHERE asset_id=? ORDER BY id DESC LIMIT ?',(asset_id,limit)).fetchall())]
@api.post('/api/predict')
def predict(body:Reading):return PREDICTOR.predict(body.model_dump())
@api.post('/api/readings')
def record(body:AssetReading):
    values=body.model_dump();aid=values.pop('asset_id')
    with LOCK,db() as c:return add_reading(c,aid,values,'manual')
@api.post('/api/simulate')
def simulate(scenario:str=Query('normal',pattern='^(normal|stress|recovery)$')):
    rng=np.random.default_rng();out=[]
    with LOCK,db() as c:
        for a in c.execute('SELECT * FROM assets ORDER BY id').fetchall():
            base={'normal':.55,'stress':2.8,'recovery':.1}[scenario]+rng.uniform(0,.65)
            row=sensors(rng,1,a['age'],np.array([base])).iloc[0].to_dict()
            out.append(add_reading(c,a['id'],row,'simulated'))
    return {'added':len(out),'scenario':scenario}
@api.get('/api/overview')
def overview():
    with db() as c:
        a=assets(); statuses={k:sum(x['status']==k for x in a) for k in ['normal','watch','critical']}
        return {'assets':len(a),'statuses':statuses,'average_risk':sum(x['risk'] for x in a)/len(a) if a else 0,'open_alerts':c.execute('SELECT COUNT(*) FROM alerts WHERE ack=0').fetchone()[0], 'readings':c.execute('SELECT COUNT(*) FROM readings').fetchone()[0],'open_orders':c.execute("SELECT COUNT(*) FROM work_orders WHERE status='open'").fetchone()[0], 'anomalies':sum(x['anomaly'] for x in a)}
@api.get('/api/alerts')
def alerts():
    with db() as c:return [dict(r) for r in c.execute('SELECT * FROM alerts ORDER BY ack,id DESC LIMIT 300')]
@api.post('/api/alerts/{alert_id}/ack')
def acknowledge(alert_id:int):
    with LOCK,db() as c:
        if not c.execute('UPDATE alerts SET ack=1 WHERE id=?',(alert_id,)).rowcount:raise HTTPException(404,'Alert not found')
    return {'ok':True}
@api.get('/api/work-orders')
def work_orders():
    with db() as c:return [dict(r) for r in c.execute('SELECT * FROM work_orders ORDER BY id DESC LIMIT 300')]
@api.post('/api/work-orders')
def create_order(body:WorkOrder):
    with LOCK,db() as c:
        check_asset(c,body.asset_id)
        if len(body.title.strip())<3:raise HTTPException(422,'Enter a nonblank task description')
        cur=c.execute('INSERT INTO work_orders(asset_id,created,title,priority) VALUES(?,?,?,?)',(body.asset_id,now(),body.title.strip(),body.priority));return {'id':cur.lastrowid}
@api.post('/api/work-orders/{order_id}/close')
def close_order(order_id:int):
    with LOCK,db() as c:
        if not c.execute("UPDATE work_orders SET status='closed' WHERE id=?",(order_id,)).rowcount:raise HTTPException(404,'Work order not found')
    return {'ok':True}
@api.post('/api/import')
def import_csv(body:ImportRequest):
    reader=csv.DictReader(io.StringIO(body.csv));required={'asset_id',*FEATURES}
    if not reader.fieldnames or set(reader.fieldnames)!=required or len(reader.fieldnames)!=len(required):raise HTTPException(422,'CSV columns must be exactly asset_id and the seven sensor fields')
    rows=[]
    with LOCK,db() as c:
        for i,row in enumerate(reader,2):
            if i>1001:raise HTTPException(422,'Maximum 1000 rows per upload')
            try:
                parsed=AssetReading.model_validate(row).model_dump();aid=parsed.pop('asset_id');check_asset(c,aid);rows.append((aid,parsed))
            except Exception as e:raise HTTPException(422,f'Invalid row {i}: check asset ID, numeric values and ranges') from e
        if not rows:raise HTTPException(422,'CSV contains no data rows')
        for aid,values in rows:add_reading(c,aid,values,'csv')
    return {'added':len(rows)}
@api.get('/api/export')
def export():
    with db() as c: rows=[decode(r) for r in c.execute('SELECT * FROM readings ORDER BY id DESC LIMIT 10000')]
    s=io.StringIO();w=csv.DictWriter(s,fieldnames=['id','asset_id','ts','source',*FEATURES,'risk','status','anomaly']);w.writeheader();w.writerows(rows)
    return StreamingResponse(iter([s.getvalue()]),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="assetpulse-telemetry.csv"'})
api.mount('/',StaticFiles(directory=ROOT/'static',html=True),name='web')
