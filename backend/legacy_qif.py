import argparse, io, zipfile, urllib.request
import numpy as np
import pandas as pd
from scipy.linalg import expm
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor

def download(start, days, symbol="BTCUSDT"):
    frames=[]
    for d in pd.date_range(start, periods=days):
        name=f'{symbol}-1m-{d:%Y-%m-%d}'
        url=f'https://data.binance.vision/data/spot/daily/klines/{symbol}/1m/{name}.zip'
        with urllib.request.urlopen(url,timeout=60) as r: raw=r.read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            frames.append(pd.read_csv(z.open(z.namelist()[0]),header=None,usecols=range(6),names=['time','open','high','low','close','volume']))
    return pd.concat(frames,ignore_index=True)

def reservoir(x, n=6, seed=42, coupling=1.):
    rng=np.random.default_rng(seed); D=2**n
    X=np.array([[0,1],[1,0]]); Z=np.diag([1.,-1.]); I=np.eye(2)
    def op(a,i):
        out=np.ones((1,1))
        for j in range(n): out=np.kron(out,a if j==i else I)
        return out
    zs=[op(Z,i) for i in range(n)]; xs=[op(X,i) for i in range(n)]
    pairs=[zs[i]@zs[j] for i in range(n) for j in range(i+1,n)]
    H=sum(rng.uniform(-1,1)*p*coupling for p in pairs)+sum(rng.uniform(.3,1)*p for p in xs)
    U=expm(-.7j*H); Ud=U.conj().T
    obs=np.array([np.diag(p) for p in zs+pairs]); m=D//4
    memory=np.eye(m,dtype=complex)/m; out=[]
    for row in x:
        v=np.array([1.])
        for a,b,c in row.reshape(2,3):
            theta=np.pi*(.5+.5*np.tanh(a+b/2)); phase=np.pi*np.tanh(c)
            v=np.kron(v,[np.cos(theta/2),np.exp(1j*phase)*np.sin(theta/2)])
        rho=U@np.kron(np.outer(v,v.conj()),memory)@Ud
        out.append(obs@rho.diagonal().real)
        memory=np.trace(rho.reshape(4,m,4,m),axis1=0,axis2=2)
    return np.asarray(out)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--start',default='2025-01-01'); p.add_argument('--days',type=int,default=7); p.add_argument('--interval',type=int,default=1); p.add_argument('--qubits',type=int,default=6); p.add_argument('--csv'); p.add_argument('--refit',type=int,default=60); a=p.parse_args()
    if a.qubits<3 or a.interval<1 or a.refit<1: p.error('qubits >=3, interval and refit >=1 required')
    d=pd.read_csv(a.csv) if a.csv else download(a.start,a.days)
    if pd.api.types.is_numeric_dtype(d.time):
        d['time']=pd.to_datetime(d.time,unit='us' if d.time.iloc[0]>1e14 else 'ms',utc=True)
    else: d['time']=pd.to_datetime(d.time,utc=True)
    d=d.set_index('time').sort_index(); d=d[~d.index.duplicated()]
    d=d.resample(f'{a.interval}min').agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum','close':'last'}).dropna()
    if not (d.index.to_series().diff().dropna()==pd.Timedelta(minutes=a.interval)).all(): raise ValueError('Missing candles: use a contiguous data segment')
    log=np.log(d.close); r=log.diff(); f=pd.DataFrame({'r':r,'r5':log.diff(5),'r15':log.diff(15),'vol':r.rolling(20).std(),'volume':np.log1p(d.volume).diff(),'range':(d.high-d.low)/d.close,'target':r.shift(-1),'price':d.close,'actual':d.close.shift(-1)},index=d.index).dropna()
    X=f.iloc[:,:6].values; y=f.target.values; n=len(y); tr=int(.6*n); te=int(.8*n)
    if tr<100: raise ValueError('Insufficient observations')
    X=StandardScaler().fit(X[:tr]).transform(X)
    Q=reservoir(X,a.qubits); Q0=reservoir(X,a.qubits,coupling=0)
    models={'quantum':(Q,Ridge),'no_interaction':(Q0,Ridge),'linear':(X,Ridge),'nonlinear':(X,HistGradientBoostingRegressor)}
    preds={'random_walk':np.zeros(n-te)}
    for name,(features,cls) in models.items():
        options=[.01,.1,1,10,100] if cls is Ridge else [3,7,15]
        def fit(k,end):
            model=Ridge(alpha=k) if cls is Ridge else cls(max_leaf_nodes=k,max_iter=100,random_state=42)
            return model.fit(features[:end],y[:end])
        k=min(options,key=lambda k:np.mean((fit(k,tr).predict(features[tr:te])-y[tr:te])**2))
        pred=[]
        for i in range(te,n):
            if (i-te)%a.refit==0: model=fit(k,i)
            pred.append(model.predict(features[i:i+1])[0])
        preds[name]=np.array(pred)
    result=pd.DataFrame({'target_close_time':f.index[te:]+pd.Timedelta(minutes=2*a.interval),'previous_price':f.price.values[te:],'actual_price':f.actual.values[te:],'actual_return':y[te:]})
    metrics=[]
    for name,pred in preds.items():
        price=result.previous_price*np.exp(pred); result[name+'_price']=price; result[name+'_return']=pred
        err=pred-y[te:]; metrics.append({'model':name,'return_rmse':np.sqrt(np.mean(err**2)),'price_mae':np.mean(abs(price-result.actual_price)),'price_rmse':np.sqrt(np.mean((price-result.actual_price)**2)),'direction_accuracy':np.mean(np.sign(pred)==np.sign(y[te:])) if name!='random_walk' else np.nan,'oos_r2':1-np.sum(err**2)/np.sum(y[te:]**2)})
    result.to_csv('qif_predictions.csv',index=False); pd.DataFrame(metrics).to_csv('qif_metrics.csv',index=False); print(pd.DataFrame(metrics).to_string(index=False))
    import matplotlib.pyplot as plt
    plt.plot(result.target_close_time.iloc[:300],result.actual_price.iloc[:300],label='Actual'); plt.plot(result.target_close_time.iloc[:300],result.quantum_price.iloc[:300],label='Quantum forecast'); plt.legend(); plt.xticks(rotation=30); plt.tight_layout(); plt.savefig('qif_forecast.png',dpi=150)
if __name__=='__main__': main()
