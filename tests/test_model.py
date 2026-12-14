import unittest
import numpy as np
import pandas as pd
from backend.model import evaluate
class TestModel(unittest.TestCase):
    def test_smoke(self):
        rng=np.random.default_rng(2); p=100*np.exp(np.cumsum(rng.normal(0,.001,400)))
        d=pd.DataFrame(dict(close=p,open=p,high=p*1.001,low=p*.999,volume=rng.uniform(1,10,400)),index=pd.date_range('2025-01-01',periods=400,freq='min',tz='UTC'))
        r=evaluate(d,1,3); self.assertEqual(len(r['metrics']),7); self.assertTrue(r['predictions']); self.assertTrue(np.isfinite(r['next_forecast']['price']))
