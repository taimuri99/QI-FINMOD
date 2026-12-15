"""Extensible diagnostics for the input-memory bipartition."""
import numpy as np

def entropy(r):
    v=np.linalg.eigvalsh(r).clip(0,1); v=v[v>1e-12]
    return float(-sum(v*np.log2(v)))

def negativity(r,a,b):
    pt=r.reshape(a,b,a,b).transpose(0,3,2,1).reshape(a*b,a*b)
    return float(-np.minimum(np.linalg.eigvalsh(pt),0).sum())

REGISTRY={
 'input_entropy': lambda r,a,b,p: entropy(np.trace(r.reshape(a,b,a,b),axis1=1,axis2=3)),
 'memory_entropy': lambda r,a,b,p: entropy(np.trace(r.reshape(a,b,a,b),axis1=0,axis2=2)),
 'negativity': lambda r,a,b,p: negativity(r,a,b),
 'log_negativity': lambda r,a,b,p: float(np.log2(1+2*negativity(r,a,b))),
 'coherence_l1': lambda r,a,b,p: float(np.abs(r-np.diag(r.diagonal())).sum()),
 'trace_distance': lambda r,a,b,p: None if p is None else float(np.abs(np.linalg.eigvalsh(r-p)).sum()/2),
}

def measure(r,a,b,previous):
    return {k:fn(r,a,b,previous) for k,fn in REGISTRY.items()}

def snapshot(r,index):
    return dict(index=index,real=r.real.tolist(),imag=r.imag.tolist(),eigenvalues=np.linalg.eigvalsh(r).clip(0,1).tolist())
