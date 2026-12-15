"""Held-out linear reconstruction of past standardized financial inputs."""
import numpy as np
from sklearn.linear_model import Ridge

def reconstruction(states,inputs,train_end,test_start,test_end,max_lag=24):
    result=[]
    for lag in range(1,min(max_lag,train_end-2)+1):
        target=inputs[:-lag]; z=states[lag:]; cut=train_end-lag
        actual=target[test_start-lag:test_end-lag]
        pred=Ridge(alpha=1).fit(z[:cut],target[:cut]).predict(z[test_start-lag:test_end-lag])
        scores=[]
        for x,y in zip(actual.T,pred.T):
            if len(x)>2 and np.std(x)>1e-12 and np.std(y)>1e-12: scores.append(float(np.corrcoef(x,y)[0,1]**2))
        result.append(dict(lag=lag,mean_r2=float(np.mean(scores)) if scores else None,valid_features=len(scores)))
    return result
