import sqlite3, threading, time
from pathlib import Path
import pandas as pd
import httpx
from .model import evaluate
DB=Path(__file__).resolve().parents[1]/'data'/'live.sqlite3'
stop=threading.Event(); guard=threading.Lock(); worker=None; status={'state':'stopped'}
def connect():
    c=sqlite3.connect(DB,timeout=20); c.execute('CREATE TABLE IF NOT EXISTS forecasts(symbol TEXT,target TEXT,created TEXT,predicted REAL,actual REAL, PRIMARY KEY(symbol,target))'); return c

def history():
    with connect() as c:
        return [dict(zip(['symbol','target','created','predicted','actual'],r)) for r in c.execute('SELECT * FROM forecasts ORDER BY target DESC LIMIT 500')]

def tick(symbol):
    response=httpx.get('https://api.binance.com/api/v3/klines',params={'symbol':symbol,'interval':'1m','limit':1000},timeout=20); response.raise_for_status(); rows=response.json(); now=pd.Timestamp.now(tz='UTC'); d=pd.DataFrame([r[:6] for r in rows],columns=['time','open','high','low','close','volume']); d.time=pd.to_datetime(d.time,unit='ms',utc=True); d=d.set_index('time').astype(float); d=d[d.index+pd.Timedelta(minutes=1)<=now]
    if not (d.index.to_series().diff().dropna()==pd.Timedelta(minutes=1)).all(): raise ValueError('Missing live candles')
    with connect() as c:
        for t,p in d.close.items(): c.execute('UPDATE forecasts SET actual=? WHERE symbol=? AND target=? AND actual IS NULL',(float(p),symbol,(t+pd.Timedelta(minutes=1)).isoformat()))
        target=(d.index[-1]+pd.Timedelta(minutes=2)).isoformat()
        if c.execute('SELECT 1 FROM forecasts WHERE symbol=? AND target=?',(symbol,target)).fetchone(): return
    result=evaluate(d,1,3,diagnostics=False,refit=300); forecast=result['next_forecast']; created=pd.Timestamp.now(tz='UTC')
    if created>=pd.Timestamp(target): raise ValueError('Forecast missed deadline; not recorded')
    with connect() as c: c.execute('INSERT OR IGNORE INTO forecasts VALUES(?,?,?,?,NULL)',(symbol,target,created.isoformat(),forecast['price']))

def loop(symbol):
    while not stop.is_set():
        try: tick(symbol); status.update(state='running',error=None)
        except Exception as e: status.update(state='retrying',error=str(e))
        stop.wait(10)
    status.update(state='stopped')

def start(symbol):
    global worker
    with guard:
        if worker and worker.is_alive(): raise ValueError('Worker already active')
        stop.clear(); status.update(state='starting',symbol=symbol,error=None); worker=threading.Thread(target=loop,args=(symbol,),daemon=True); worker.start()
