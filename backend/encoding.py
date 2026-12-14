"""Train-only projection adapters; legacy reservoir remains unchanged."""
from sklearn.decomposition import PCA
import numpy as np

def encode(x,train_end,inputs,method,seed):
    if method=='grouped': return x
    width=min(x.shape[1],2*inputs)
    if method=='pca': z=PCA(n_components=width).fit(x[:train_end]).transform(x)
    elif method=='projection': z=x@ (np.random.default_rng(seed).normal(size=(x.shape[1],width))/np.sqrt(x.shape[1]))
    else: raise ValueError('Unknown encoding method')
    return np.clip(z,-8,8)
