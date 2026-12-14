"""Causal feature registry. Register new OHLCV features here, not in the model."""
import numpy as np
import pandas as pd
REGISTRY = {}
def feature(name, group, description):
    def register(fn):
        REGISTRY[name] = (group, description, fn)
        return fn
    return register

def catalog():
    return [{'id':k,'group':v[0],'description':v[1]} for k,v in REGISTRY.items()]

def ratio(a,b):
    return a / b.replace(0,np.nan)

def register(name,group,description,fn):
    feature(name,group,description)(fn)

for name,desc,fn in [
 ('r','One-bar log return',lambda d,w:np.log(d.close).diff()),
 ('r5','Five-bar log return',lambda d,w:np.log(d.close).diff(5)),
 ('r15','Fifteen-bar log return',lambda d,w:np.log(d.close).diff(15)),
 ('vol','Rolling return standard deviation',lambda d,w:np.log(d.close).diff().rolling(w).std()),
 ('volume','Log volume change',lambda d,w:np.log1p(d.volume).diff()),
 ('range','High-low range / close',lambda d,w:(d.high-d.low)/d.close)]:
    register(name,'baseline',desc,fn)
BASELINE=tuple(REGISTRY)
def r(d): return np.log(d.close).diff()
def ema(d,w): return d.close.ewm(span=w,adjust=False,min_periods=w).mean()
def entropy(a):
    p=np.bincount(np.sign(a).astype(int)+1,minlength=3)/len(a); p=p[p>0]; return -np.sum(p*np.log2(p))
def permutation(a):
    patterns=np.argsort(np.lib.stride_tricks.sliding_window_view(a,3),axis=1,kind='stable'); _,c=np.unique(patterns,axis=0,return_counts=True); p=c/c.sum(); return -np.sum(p*np.log2(p))/np.log2(6)
for name,group,desc,fn in [
 ('acceleration','momentum','Change in log return',lambda d,w:r(d).diff()),
 ('rsi','momentum','Rolling RSI, 0–100',lambda d,w:100*r(d).clip(lower=0).rolling(w).mean()/(r(d).abs().rolling(w).mean().replace(0,np.nan))),
 ('ema_deviation','momentum','Close / EMA minus one',lambda d,w:d.close/ema(d,w)-1),
 ('macd','momentum','Normalized fast minus slow EMA',lambda d,w:(ema(d,max(2,w//2))-ema(d,w))/d.close),
 ('bollinger','momentum','Rolling price z-score',lambda d,w:ratio(d.close-d.close.rolling(w).mean(),d.close.rolling(w).std())),
 ('slope','momentum','Rolling log-price slope',lambda d,w:np.log(d.close).rolling(w).apply(lambda a:np.polyfit(np.arange(len(a)),a,1)[0],raw=True)),
 ('realized_vol','risk','Square root of trailing squared returns',lambda d,w:np.sqrt(r(d).pow(2).rolling(w).sum())),
 ('ewma_vol','risk','EWMA return RMS',lambda d,w:np.sqrt(r(d).pow(2).ewm(span=w,adjust=False,min_periods=w).mean())),
 ('parkinson','risk','Parkinson per-bar volatility',lambda d,w:np.sqrt(np.log(d.high/d.low).pow(2).rolling(w).mean()/(4*np.log(2)))),
 ('garman_klass','risk','Garman-Klass per-bar volatility',lambda d,w:np.sqrt((.5*np.log(d.high/d.low)**2-(2*np.log(2)-1)*np.log(d.close/d.open)**2).rolling(w).mean().clip(lower=0))),
 ('atr','risk','Normalized average true range',lambda d,w:pd.concat([d.high-d.low,(d.high-d.close.shift()).abs(),(d.low-d.close.shift()).abs()],axis=1).max(axis=1).rolling(w).mean()/d.close),
 ('downside','risk','Downside return RMS',lambda d,w:np.sqrt(r(d).clip(upper=0).pow(2).rolling(w).mean())),
 ('relative_volume','volume','Volume relative to trailing mean',lambda d,w:ratio(d.volume,d.volume.rolling(w).mean())),
 ('volume_momentum','volume','Multi-bar log volume change',lambda d,w:np.log1p(d.volume).diff(w)),
 ('obv_change','volume','Trailing signed volume / total volume',lambda d,w:ratio((np.sign(r(d))*d.volume).rolling(w).sum(),d.volume.rolling(w).sum())),
 ('illiquidity','volume','Amihud proxy using close times base volume',lambda d,w:ratio(r(d).abs(),d.close*d.volume).rolling(w).mean()),
 ('money_flow','volume','Positive typical-price flow share',lambda d,w:ratio((((d.high+d.low+d.close)/3)*d.volume).where(((d.high+d.low+d.close)/3).diff()>0,0).rolling(w).sum(),(((d.high+d.low+d.close)/3)*d.volume).rolling(w).sum())),
 ('shannon','information','Return-sign Shannon entropy in bits',lambda d,w:r(d).rolling(w).apply(entropy,raw=True)),
 ('permutation','information','Normalized order-3 permutation entropy',lambda d,w:r(d).rolling(w).apply(permutation,raw=True)),
 ('autocorrelation','information','Lag-one rolling return correlation',lambda d,w:r(d).rolling(w).corr(r(d).shift())),
 ('skewness','information','Rolling return skewness',lambda d,w:r(d).rolling(w).skew()),
 ('kurtosis','information','Rolling excess return kurtosis',lambda d,w:r(d).rolling(w).kurt()),
 ('trend_regime','regime','Sign of trailing cumulative return',lambda d,w:np.sign(np.log(d.close).diff(w))),
 ('vol_regime','regime','Volatility relative to trailing volatility mean',lambda d,w:ratio(r(d).rolling(w).std(),r(d).rolling(w).std().rolling(w).mean())),
 ('volume_regime','regime','Volume above trailing mean indicator',lambda d,w:(d.volume>d.volume.rolling(w).mean()).astype(float).where(d.volume.rolling(w).mean().notna()))]:
    register(name,group,desc,fn)

def build(d,w,feature_set='all',selected=None):
    keys=list(selected or (BASELINE if feature_set=='all' else BASELINE[:3] if feature_set=='returns' else REGISTRY))
    if not keys or len(set(keys))!=len(keys) or any(k not in REGISTRY for k in keys): raise ValueError('Invalid feature selection')
    return pd.DataFrame({k:REGISTRY[k][2](d,w) for k in keys},index=d.index).replace([np.inf,-np.inf],np.nan)
