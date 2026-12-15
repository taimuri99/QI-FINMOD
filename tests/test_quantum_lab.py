import unittest
import numpy as np
from backend.quantum_diagnostics import measure
from backend.quantum import reservoir
from backend.memory import reconstruction
class QuantumLabTest(unittest.TestCase):
    def test_bell(self):
        v=np.array([1,0,0,1])/np.sqrt(2); r=np.outer(v,v)
        d=measure(r,2,2,r)
        self.assertAlmostEqual(d['negativity'],.5)
        self.assertAlmostEqual(d['memory_entropy'],1)
        self.assertAlmostEqual(d['trace_distance'],0)
    def test_snapshot(self):
        lab={}; x=np.random.default_rng(1).normal(size=(100,4)); q,_=reservoir(x,n=3,lab=lab)
        r=np.array(lab['snapshot']['real'])+1j*np.array(lab['snapshot']['imag'])
        self.assertAlmostEqual(np.trace(r).real,1); self.assertGreaterEqual(np.linalg.eigvalsh(r).min(),-1e-10)
        self.assertEqual(len(reconstruction(q,x,60,80,100)),24)
