from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, model_validator
from datetime import date
from threading import Lock
from typing import Literal
import json, uuid, os, secrets, base64, logging, tempfile
from fastapi import Request as HTTPRequest
from fastapi.responses import HTMLResponse, JSONResponse
from .market_data import load
from .errors import ResearchInputError
from .model import evaluate
from . import live
ROOT=Path(__file__).resolve().parents[1]; app=FastAPI(title='QIF',version='0.8'); lock=Lock()
CLOUD = os.getenv('QIF_CLOUD') == '1'
PASSWORD = os.getenv('QIF_PASSWORD', '')
if CLOUD and len(PASSWORD) < 20:
    raise RuntimeError('Set QIF_PASSWORD to at least 20 characters')
DATA_DIR = ROOT / 'data'
DATA_DIR.mkdir(exist_ok=True)
logger = logging.getLogger(__name__)


def save_experiment(result):
    # Serialize first, then publish atomically. History readers never see partial JSON.
    payload = json.dumps(result, allow_nan=False)
    target = DATA_DIR / f"{result['run_id']}.json"
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=DATA_DIR,
                                         suffix='.tmp', delete=False) as handle:
            temp = Path(handle.name)
            handle.write(payload)
        os.replace(temp, target)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


@app.middleware('http')
async def protect(request: HTTPRequest, call_next):
    if CLOUD and request.url.path not in ('/', '/api/health'):
        try:
            scheme, token = request.headers.get('authorization', '').split(' ', 1)
            user, password = base64.b64decode(token, validate=True).decode().split(':', 1)
            valid = scheme.lower() == 'basic' and secrets.compare_digest(user.encode(), b'researcher') and secrets.compare_digest(password.encode(), PASSWORD.encode())
        except (ValueError, UnicodeError):
            valid = False
        if not valid:
            return JSONResponse({'detail':'Research login required'}, status_code=401, headers={'WWW-Authenticate':'Basic realm="QIF Research", charset="UTF-8"','Cache-Control':'no-store'})
    if CLOUD and request.method not in ('GET','HEAD','OPTIONS'):
        if request.headers.get('sec-fetch-site') == 'cross-site':
            return JSONResponse({'detail':'Cross-site request denied'}, status_code=403)
        origin = request.headers.get('origin')
        if origin and origin != 'https://' + request.headers.get('host',''):
            return JSONResponse({'detail':'Origin denied'}, status_code=403)
    response = await call_next(request)
    if CLOUD:
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
    return response

class Request(BaseModel):
    start:date=date(2025,1,1); days:int=Field(3,ge=1,le=30); interval:Literal[1,5,15,60]=5; qubits:int=Field(4,ge=3,le=6); local:bool=False
    symbol:Literal['BTCUSDT','ETHUSDT','SOLUSDT']='BTCUSDT'; coupling:float=Field(1,ge=0,le=2); tau:float=Field(.7,ge=.1,le=5); inputs:int=Field(2,ge=1,le=3); encoding:float=Field(1,ge=.1,le=3); noise:float=Field(0,ge=0,le=.1); seed:int=Field(42,ge=0,le=2147483647); lookback:int=Field(20,ge=5,le=120); refit:int=Field(60,ge=10,le=1000); diagnostics:bool=True; feature_set:Literal['all','returns','expanded']='all'
    selected_features:list[str]|None=Field(None,max_length=64); horizon:int=Field(1,ge=1,le=24); encoding_method:Literal['grouped','pca','projection']='grouped'
    simulator:Literal["numpy","qiskit"]="numpy"
    @model_validator(mode='after')
    def check(self):
        if self.inputs>=self.qubits: raise ValueError('At least one memory qubit required')
        return self
@app.get('/')
def home():
    if CLOUD:
        return HTMLResponse("""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>QIF Research</title><style>body{font:17px system-ui;background:#101722;color:#e4edf8;margin:0}main{max-width:720px;margin:12vh auto;padding:32px}a{color:#8edbd0}p{line-height:1.7;color:#aabbd0}</style><main><small>QIF / RESEARCH PLATFORM</small><h1>Quantum Information Forecaster</h1><p>Experimental financial forecasting with simulated quantum reservoirs. Research access is restricted. No trading or proven predictive advantage.</p><p><a href="/research">Open research terminal →</a></p><p><a href="/api/health">Service status</a> · <a href="https://github.com/taimuri99/QI-FINMOD">Source code</a></p></main></html>""")
    return FileResponse(ROOT/'frontend/index.html')
@app.get('/research')
def research(): return FileResponse(ROOT/'frontend/index.html')
@app.get('/api/health')
def health(): return {'status':'ok','version':'0.8','cloud':CLOUD}
@app.get('/api/simulators')
def simulators():
    from .simulators import available
    return available()
@app.get('/api/features')
def features():
    from .features import catalog
    return catalog()
@app.post('/api/backtest')
def backtest(req:Request):
    if req.simulator=="qiskit" and not simulators()["qiskit"]:
        raise HTTPException(400,"Qiskit is not installed on this server; install requirements-qiskit.txt and restart")
    if CLOUD and (req.local or req.qubits > 4 or req.days > 3 or req.days*1440//req.interval > 1000):
        raise HTTPException(400,'Cloud limits: archive only, up to 4 qubits, 3 days and 1000 candles. Try 3 days / 5 minutes.')
    if not lock.acquire(blocking=False): raise HTTPException(409,'Experiment already running')
    try:
        d = load(req.start, req.days, req.interval, req.local, req.symbol)
        result = evaluate(d, **req.model_dump(exclude={'start','days','local','symbol'}))
        result.update(source='local CSV (user supplied)' if req.local else f'Binance {req.symbol} archive',
                      run_id=uuid.uuid4().hex, config=req.model_dump(mode='json'))
        save_experiment(result)
        return result
    except ResearchInputError as exc:
        # Only deliberately authored validation messages are exposed publicly.
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        logger.exception('Backtest failed')
        raise HTTPException(500, 'Backtest failed; check service logs' if CLOUD else str(exc)) from exc
    finally:
        lock.release()
@app.get('/api/experiments')
def experiments():
    results = []
    for p in sorted(DATA_DIR.glob('*.json')):
        try:
            d = json.loads(p.read_text(encoding='utf-8'))
            if not isinstance(d, dict) or d.get('run_id') != p.stem or uuid.UUID(p.stem).hex != p.stem:
                continue
            if not isinstance(d.get('config'), dict) or not isinstance(d.get('metrics'), list):
                continue
            if not isinstance(d.get('source'), str):
                continue
            # Reject nonstandard JSON numbers before constructing the response.
            json.dumps(d['metrics'], allow_nan=False)
            json.dumps(d['config'], allow_nan=False)
            results.append({k:d[k] for k in ('run_id','config','metrics','source')})
        except (OSError, ValueError, UnicodeError):
            logger.warning('Skipping unreadable or invalid saved experiment: %s', p.name)
    return results
@app.get('/api/experiments/{run_id}')
def experiment(run_id:uuid.UUID):
    p=DATA_DIR/f'{run_id.hex}.json'
    if not p.exists(): raise HTTPException(404,'Not found')
    return FileResponse(p)
@app.post('/api/live/start')
def start(symbol:Literal['BTCUSDT','ETHUSDT','SOLUSDT']='BTCUSDT'):
    if CLOUD: raise HTTPException(403,'Live worker disabled on initial cloud deployment')
    try: live.start(symbol); return live.status
    except ValueError as e: raise HTTPException(409,str(e))
@app.post('/api/live/stop')
def stop(): live.stop.set(); return {'state':'stopping'}
@app.get('/api/live')
def state(): return {'status':live.status,'predictions':live.history()}
