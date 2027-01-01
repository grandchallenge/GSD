import unittest
import numpy as np
from sampled import learn, features, closure, evaluate, split
from worlds import table

class Sampled(unittest.TestCase):
    def test_recover(self):
        u=np.array([[0,1,4,16,5,17,20,21,42,57,63,3,14,23,31,61]])
        for op in ('swap01','if01','add12'):
            truth=table((op,))
            np.testing.assert_array_equal(learn(u,truth[u],features())[0],truth)

    def test_pair_order(self):
        b=np.stack([table((op,)) for op in ('inc0','swap01')])
        bank=closure(b)
        for p in [('inc0','swap01'),('swap01','inc0')]:
            self.assertTrue((bank==table(p)).all(1).any())

    def test_false_certainty(self):
        a,b=split(4)
        truth=np.arange(64)
        bank=truth[None,:].copy()
        bank[0,b[0]]=b[1]
        r=evaluate(bank,bank,[truth],4)
        self.assertEqual((r['false_single'],r['false_forced'],r['hits']),(1,1,15))
        bank[0,a[0]]=a[1]
        r=evaluate(bank,bank,[truth],4)
        self.assertEqual((r['empty'],r['forced'],r['hits']),(1,0,0))
