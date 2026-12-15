import unittest
import numpy as np
from backend.quantum import reservoir
from backend.simulators import available

class SimulatorTests(unittest.TestCase):
    @unittest.skipUnless(available()['qiskit'], 'optional Qiskit not installed')
    def test_parity(self):
        x=np.random.default_rng(3).normal(size=(12,5))
        for n,inputs in [(3,1),(4,2),(4,3)]:
            a,b={},{}
            q,i=reservoir(x,n=n,inputs=inputs,noise=.03,diagnostics=True,lab=a)
            r,j=reservoir(x,n=n,inputs=inputs,noise=.03,diagnostics=True,lab=b,simulator='qiskit')
            np.testing.assert_allclose(q,r,atol=1e-9)
            np.testing.assert_allclose(i,j,atol=1e-6)
            np.testing.assert_allclose(a['snapshot']['real'],b['snapshot']['real'],atol=1e-9)
            np.testing.assert_allclose(a['snapshot']['imag'],b['snapshot']['imag'],atol=1e-9)
