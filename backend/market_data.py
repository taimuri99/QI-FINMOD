import pandas as pd
from .legacy_qif import download
from pathlib import Path

def load(start, days, interval, local=False, symbol="BTCUSDT"):
    d = pd.read_csv(Path(__file__).resolve().parents[1]/'data'/'market.csv') if local else download(start, days, symbol)
    if pd.api.types.is_numeric_dtype(d.time):
        v=d.time.iloc[0]; unit='us' if v>1e14 else 'ms' if v>1e11 else 's'
        d.time=pd.to_datetime(d.time,unit=unit,utc=True)
    else: d.time=pd.to_datetime(d.time,utc=True)
    d=d.set_index('time').sort_index()
    if d.index.has_duplicates: raise ValueError('Duplicate timestamps')
    cols=['open','high','low','close','volume']; d=d[cols].apply(pd.to_numeric)
    if d.isna().any().any() or (d[cols[:4]]<=0).any().any() or (d.volume<0).any(): raise ValueError('Invalid OHLCV')
    if not (d.index.to_series().diff().dropna()==pd.Timedelta(minutes=1)).all(): raise ValueError('Expected contiguous one-minute candles')
    if d.index[-1]+pd.Timedelta(minutes=1)>pd.Timestamp.now(tz='UTC'): raise ValueError('Unclosed candle')
    g=d.resample(f'{interval}min'); counts=g.size(); d=g.agg(dict(open='first',high='max',low='min',close='last',volume='sum'))[counts==interval]
    return d
