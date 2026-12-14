import numpy as np
from scipy.linalg import expm

def entropy(r):
    v=np.linalg.eigvalsh(r).clip(0,1); v=v[v>1e-12]; return float(-sum(v*np.log2(v)))

def reservoir(x,n=4,seed=42,coupling=1.,tau=.7,inputs=2,encoding=1.,noise=0.,diagnostics=False):
    rng=np.random.default_rng(seed); D=2**n; A=2**inputs; B=D//A
    bits=((np.arange(D)[:,None] >> np.arange(n-1,-1,-1))&1); z=1-2*bits
    obs=np.column_stack([z]+[z[:,i]*z[:,j] for i in range(n) for j in range(i+1,n)])
    H=np.diag(obs[:,n:]@rng.uniform(-1,1,obs.shape[1]-n)*coupling)
    for i,h in enumerate(rng.uniform(.3,1,n)): H[np.arange(D),np.arange(D)^(1<<(n-1-i))]+=h
    U=expm(-1j*tau*H); Ud=U.conj().T; mem=np.eye(B)/B; prev=None; out=[]; info=[]
    for row in x:
        v=np.array([1.]); groups=np.array_split(row,inputs)
        for g in groups:
            a=np.pi*(.5+.5*np.tanh(encoding*g[0])); p=np.pi*np.tanh(encoding*np.mean(g[1:])) if len(g)>1 else 0
            v=np.kron(v,[np.cos(a/2),np.exp(1j*p)*np.sin(a/2)])
        rho=U@np.kron(np.outer(v,v.conj()),mem)@Ud
        if noise: rho=(1-noise)*rho+noise*np.eye(D)/D
        mem=np.trace(rho.reshape(A,B,A,B),axis1=0,axis2=2)
        out.append(rho.diagonal().real@obs)
        if diagnostics:
            s=entropy(rho); sa=entropy(np.trace(rho.reshape(A,B,A,B),axis1=1,axis2=3)); sb=entropy(mem)
            fidelity=1.
            if prev is not None:
                w,V=np.linalg.eigh(prev); root=(V*np.sqrt(w.clip(0)))@V.conj().T; fidelity=float(np.sum(np.sqrt(np.linalg.eigvalsh(root@rho@root).clip(0)))**2)
            info.append([s,max(0,sa+sb-s),float(np.sum(abs(rho)**2)),min(1,fidelity)]); prev=rho
    return np.asarray(out),np.asarray(info)
