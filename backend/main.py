from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, model_validator
from datetime import date
from threading import Lock
from typing import Literal
import json, uuid
from .market_data import load
from .model import evaluate
from . import live
ROOT=Path(__file__).resolve().parents[1]; app=FastAPI(title='QIF',version='0.2'); lock=Lock()
class Request(BaseModel):
    start:date=date(2025,1,1); days:int=Field(3,ge=1,le=30); interval:Literal[1,5,15,60]=5; qubits:int=Field(4,ge=3,le=6); local:bool=False
    symbol:Literal['BTCUSDT','ETHUSDT','SOLUSDT']='BTCUSDT'; coupling:float=Field(1,ge=0,le=2); tau:float=Field(.7,ge=.1,le=5); inputs:int=Field(2,ge=1,le=3); encoding:float=Field(1,ge=.1,le=3); noise:float=Field(0,ge=0,le=.1); seed:int=Field(42,ge=0,le=2147483647); lookback:int=Field(20,ge=5,le=120); refit:int=Field(60,ge=10,le=1000); diagnostics:bool=True; feature_set:Literal['all','returns']='all'
    @model_validator(mode='after')
    def check(self):
        if self.inputs>=self.qubits: raise ValueError('At least one memory qubit required')
        return self
@app.get('/')
def home(): return FileResponse(ROOT/'frontend/index.html')
@app.get('/api/health')
def health(): return {'status':'ok','version':'0.2'}
@app.post('/api/backtest')
def backtest(req:Request):
    if not lock.acquire(blocking=False): raise HTTPException(409,'Experiment already running')
    try:
        d=load(req.start,req.days,req.interval,req.local,req.symbol); result=evaluate(d,**req.model_dump(exclude={'start','days','local','symbol'})); result.update(source='local CSV (user supplied)' if req.local else f'Binance {req.symbol} archive',run_id=uuid.uuid4().hex,config=req.model_dump(mode='json')); (ROOT/'data'/f"{result['run_id']}.json").write_text(json.dumps(result,allow_nan=False)); return result
    except Exception as e: raise HTTPException(400,str(e)) from e
    finally: lock.release()
@app.get('/api/experiments')
def experiments():
    return [{k:d[k] for k in ('run_id','config','metrics','source')} for p in sorted((ROOT/'data').glob('*.json')) if (d:=json.loads(p.read_text())) and 'run_id' in d]
@app.get('/api/experiments/{run_id}')
def experiment(run_id:uuid.UUID):
    p=ROOT/'data'/f'{run_id.hex}.json'
    if not p.exists(): raise HTTPException(404,'Not found')
    return FileResponse(p)
@app.post('/api/live/start')
def start(symbol:Literal['BTCUSDT','ETHUSDT','SOLUSDT']='BTCUSDT'):
    try: live.start(symbol); return live.status
    except ValueError as e: raise HTTPException(409,str(e))
@app.post('/api/live/stop')
def stop(): live.stop.set(); return {'state':'stopping'}
@app.get('/api/live')
def state(): return {'status':live.status,'predictions':live.history()}
