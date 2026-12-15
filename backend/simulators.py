"""Interchangeable density-matrix evolution; input subsystem is most significant."""
from importlib.util import find_spec
import numpy as np

def available():
    return {"numpy": True, "qiskit": find_spec("qiskit") is not None}

def engine(name,U,inputs,n):
    if name == "numpy":
        return lambda rho: U@rho@U.conj().T, lambda rho: np.trace(rho.reshape(2**inputs,2**(n-inputs),2**inputs,2**(n-inputs)),axis1=0,axis2=2)
    if name != "qiskit": raise ValueError("Unknown simulator")
    try:
        from qiskit.quantum_info import DensityMatrix, Operator, partial_trace
    except ImportError as e:
        raise ValueError("Install optional Qiskit dependencies: pip install -r requirements-qiskit.txt") from e
    op=Operator(U)
    return lambda rho: DensityMatrix(rho).evolve(op).data, lambda rho: partial_trace(DensityMatrix(rho),list(range(n-inputs,n))).data
