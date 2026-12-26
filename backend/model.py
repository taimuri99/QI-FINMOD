import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from .quantum import reservoir
from .features import build
from .encoding import encode
from .errors import ResearchInputError
from .market_data import validate_candles

def evaluate(d,interval,qubits, coupling=1.,tau=.7,inputs=2,encoding=1.,noise=0.,seed=42,lookback=20,refit=60,diagnostics=True,feature_set='all',**kwargs):
    d = validate_candles(d, interval)
    if not 1 <= inputs < qubits:
        raise ResearchInputError('Keep at least one input qubit and one memory qubit.')
    horizon=int(kwargs.get('horizon',1)); method=kwargs.get('encoding_method','grouped'); selected=kwargs.get('selected_features')
    if horizon < 1 or refit < 1:
        raise ResearchInputError('Forecast horizon and refit period must be positive.')
    log = np.log(d.close)
    try:
        f = build(d,lookback,feature_set,selected)
    except ValueError as exc:
        raise ResearchInputError('Invalid feature selection; choose distinct registered features.') from exc
    if f.shape[1] < inputs:
        raise ResearchInputError(
            f'Only {f.shape[1]} financial feature(s) selected for {inputs} input qubits. '
            'Select more features or reduce input qubits.'
        )
    valid=np.flatnonzero(f.notna().all(axis=1).values)
    if not len(valid): raise ResearchInputError('No usable features. Increase the data window or choose other features.')
    f=f.iloc[valid[0]:]
    if f.isna().any().any():
        invalid = ', '.join(f.columns[f.isna().any()].tolist())
        raise ResearchInputError(f'Undefined feature values: {invalid}. Select other features or a different data window.')
    X=f.values; y=(log.shift(-horizon)-log).reindex(f.index).values; n=len(X)-horizon; tr=int(n*.6); te=int(n*.8)
    if tr-horizon<100 or te-tr<horizon:
        raise ResearchInputError(
            f'Insufficient data: {len(d)} candles, {n if n >= 0 else 0} usable labeled observations; '
            'increase days or use a shorter candle interval, lookback or forecast horizon.'
        )
    X=StandardScaler().fit(X[:tr]).transform(X); X=np.clip(X,-8,8)
    Z=encode(X,tr,inputs,method,seed)
    # All input qubits must receive a nonempty encoded group.
    if Z.shape[1] < inputs:
        raise ResearchInputError('Encoded input has fewer components than input qubits.')
    simulator=kwargs.get("simulator","numpy")
    args=dict(simulator=simulator,n=qubits,seed=seed,tau=tau,inputs=inputs,encoding=encoding,noise=noise)
    lab={} if diagnostics else None
    Q,info=reservoir(Z,coupling=coupling,diagnostics=diagnostics,lab=lab,**args)
    # At zero coupling the control has exactly the same seed, dynamics and input.
    Q0 = Q if coupling == 0 else reservoir(Z,coupling=0,**args)[0]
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
        alpha=min(opts,key=lambda a:np.mean((fit(a,tr-horizon+1).predict(z[tr:te-horizon+1])-y[tr:te-horizon+1])**2))
        if name=='quantum': residuals=y[tr:te-horizon+1]-fit(alpha,tr-horizon+1).predict(z[tr:te-horizon+1])
        p=[]
        for i in range(te,n,refit): p.extend(fit(alpha,i-horizon+1).predict(z[i:min(i+refit,n)]))
        preds[name]=np.array(p); next_returns[name]=float(fit(alpha,n).predict(z[-1:])[0])
    prev=d.close.reindex(f.index).values[te:n]; actual=prev*np.exp(y[te:n]); metrics=[]; rows=[]
    for name,p in preds.items():
        err=p-y[te:n]; price=prev*np.exp(p); denom=np.sum(y[te:n]**2)
        metrics.append(dict(model=name,return_rmse=float(np.sqrt(np.mean(err**2))),price_mae=float(np.mean(abs(price-actual))),oos_r2=float(1-np.sum(err**2)/denom) if denom else None,direction_accuracy=float(np.mean(np.sign(p)==np.sign(y[te:n]))) if name!='random_walk' else None))
    for j in range(n-te):
        row=dict(origin_price=float(prev[j]),actual_return=float(y[te+j]),time=(f.index[te+j]+pd.Timedelta(minutes=(horizon+1)*interval)).isoformat(),actual=float(actual[j]),**{k:float(prev[j]*np.exp(v[j])) for k,v in preds.items()})
        if diagnostics: row.update(zip(['entropy','mutual_information','purity','fidelity'],map(float,info[te+j])))
        rows.append(row)
    if lab is not None:
        from .memory import reconstruction
        lab["series"]=lab["series"][te:n]
        lab["snapshot"]["time"]=(f.index[-1]+pd.Timedelta(minutes=interval)).isoformat()
        lab["memory"]={name:reconstruction(z,Z,tr,te,n) for name,z in [("quantum",Q),("no_interaction",Q0),("classical_reservoir",np.array(es)),("current_input",Z)]}
    price=float(d.close.iloc[-1]); q=next_returns['quantum']; lo,hi=np.quantile(residuals,[.025,.975]); return dict(simulator=simulator,quantum_lab=lab,metrics=metrics,predictions=rows,next_forecast=dict(time=(f.index[-1]+pd.Timedelta(minutes=(horizon+1)*interval)).isoformat(),price=float(price*np.exp(q)),lower=float(price*np.exp(q+lo)),upper=float(price*np.exp(q+hi))),observations=n,feature_analysis=dict(names=list(f.columns),correlation=f.iloc[:tr].corr().astype(object).where(f.iloc[:tr].corr().notna(),None).values.tolist(),training_rows=tr,series=[dict(time=t.isoformat(),**{k:float(v) for k,v in row.items()}) for t,row in f.iloc[-300:].iterrows()]),horizon=horizon,encoding_method=method,interval_coverage=float(np.mean((y[te:n]>=preds['quantum']+lo)&(y[te:n]<=preds['quantum']+hi))))
