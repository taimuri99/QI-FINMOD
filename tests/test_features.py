import unittest,json
import numpy as np
import pandas as pd
from backend.features import build,REGISTRY
from backend.model import evaluate
class FeaturesTest(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42); p=100*np.exp(np.cumsum(rng.normal(0,.003,500)))
        self.d=pd.DataFrame(dict(open=p,close=p,high=p*1.002,low=p*.998,volume=rng.uniform(1,10,len(p))),index=pd.date_range('2025-01-01',periods=len(p),freq='min',tz='UTC'))
    def test_causality(self):
        a=build(self.d,20,'expanded'); b=build(self.d.iloc[:300],20,'expanded'); pd.testing.assert_frame_equal(a.iloc[:300],b)
    def test_horizon(self):
        for method in ['grouped','pca','projection']:
            out=evaluate(self.d,1,3,horizon=6,encoding_method=method,feature_set='expanded'); json.dumps(out,allow_nan=False)
            row=out['predictions'][0]; t=pd.Timestamp(row['time'])-pd.Timedelta(minutes=1); self.assertAlmostEqual(row['actual'],self.d.loc[t,'close']); self.assertAlmostEqual(row['origin_price'],self.d.loc[t-pd.Timedelta(minutes=6),'close'])
    def test_gap(self):
        with self.assertRaises(ValueError): evaluate(self.d.drop(self.d.index[200]),1,3)
