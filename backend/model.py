import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from .quantum import reservoir

def evaluate(d,interval,qubits, coupling=1.,tau=.7,inputs=2,encoding=1.,noise=0.,seed=42,lookback=20,refit=60,diagnostics=True,feature_set='all',**kwargs):
    log=np.log(d.close); r=log.diff(); f=pd.DataFrame(dict(r=r,r5=log.diff(5),r15=log.diff(15),vol=r.rolling(lookback).std(),volume=np.log1p(d.volume).diff(),range=(d.high-d.low)/d.close)).dropna()
    if feature_set=='returns': f=f[['r','r5','r15']]
    X=f.values; y=r.shift(-1).reindex(f.index).values; n=len(X)-1; tr=int(n*.6); te=int(n*.8)
    if tr<100: raise ValueError('Insufficient data: increase days or reduce interval')
    X=StandardScaler().fit(X[:tr]).transform(X); X=np.clip(X,-8,8)
    args=dict(n=qubits,seed=seed,tau=tau,inputs=inputs,encoding=encoding,noise=noise)
    Q,info=reservoir(X,coupling=coupling,diagnostics=diagnostics,**args); Q0,_=reservoir(X,coupling=0,**args)
    rng=np.random.default_rng(seed); W=rng.normal(size=(Q.shape[1],Q.shape[1])); W*=.8/max(abs(np.linalg.eigvals(W))); V=rng.normal(size=(X.shape[1],Q.shape[1])); state=np.zeros(Q.shape[1]); es=[]
    for x in X: state=np.tanh(state@W+x@V); es.append(state.copy())
    features={'quantum':Q,'no_interaction':Q0,'linear':X,'classical_reservoir':np.array(es),'nonlinear':X}
    if diagnostics: features['quantum_information']=np.column_stack([Q,info])
    preds={'random_walk':np.zeros(n-te)}; next_returns={'random_walk':0.}; residuals=None
    for name,z in features.items():
        def fit(a,end):
            m=HistGradientBoostingRegressor(max_leaf_nodes=a,max_iter=40,random_state=seed) if name=='nonlinear' else Ridge(alpha=a)
            return m.fit(z[:end],y[:end])
        opts=[3,7] if name=='nonlinear' else [.01,.1,1,10,100]
        alpha=min(opts,key=lambda a:np.mean((fit(a,tr).predict(z[tr:te])-y[tr:te])**2))
        if name=='quantum': residuals=y[tr:te]-fit(alpha,tr).predict(z[tr:te])
        p=[]
        for i in range(te,n,refit): p.extend(fit(alpha,i).predict(z[i:min(i+refit,n)]))
        preds[name]=np.array(p); next_returns[name]=float(fit(alpha,n).predict(z[n:n+1])[0])
    prev=d.close.reindex(f.index).values[te:n]; actual=prev*np.exp(y[te:n]); metrics=[]; rows=[]
    for name,p in preds.items():
        err=p-y[te:n]; price=prev*np.exp(p); denom=np.sum(y[te:n]**2)
        metrics.append(dict(model=name,return_rmse=float(np.sqrt(np.mean(err**2))),price_mae=float(np.mean(abs(price-actual))),oos_r2=float(1-np.sum(err**2)/denom) if denom else None,direction_accuracy=float(np.mean(np.sign(p)==np.sign(y[te:n]))) if name!='random_walk' else None))
    for j in range(n-te):
        row=dict(time=(f.index[te+j]+pd.Timedelta(minutes=2*interval)).isoformat(),actual=float(actual[j]),**{k:float(prev[j]*np.exp(v[j])) for k,v in preds.items()})
        if diagnostics: row.update(zip(['entropy','mutual_information','purity','fidelity'],map(float,info[te+j])))
        rows.append(row)
    price=float(d.close.iloc[-1]); q=next_returns['quantum']; lo,hi=np.quantile(residuals,[.025,.975]); return dict(metrics=metrics,predictions=rows,next_forecast=dict(time=(f.index[-1]+pd.Timedelta(minutes=2*interval)).isoformat(),price=float(price*np.exp(q)),lower=float(price*np.exp(q+lo)),upper=float(price*np.exp(q+hi))),observations=n)
