import unittest
import numpy as np
from worlds import *
from learner import *
from run import probe,one
class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.pools=universe()
    def test_truth_table(self):
        for p in [("swap01","inc2"),("if01","add12"),("rot","if12","inc0")]:
            self.assertTrue(np.array_equal(table(p),encode([direct(p,x) for x in STATES])))
    def test_split(self):
        a,b,c=map(set,self.pools)
        self.assertTrue(a and b and c)
        self.assertFalse(a&b or b&c or a&c)
    def test_batch(self):
        t=table(("inc0",)); X,Y=batch(t,np.random.default_rng(1),32)
        self.assertEqual(X.shape,(32,108));self.assertEqual(Y.shape,(32,3))
        z=X.reshape(32,-1,4).argmax(2)
        q=z[:,-3:]
        self.assertTrue(np.array_equal(Y,STATES[t[encode(q)]]))
        self.assertTrue(all(len(set(encode(np.vstack((r[:24].reshape(4,6)[:,:3],r[-3:])))))==5 for r in z))
    def test_gradient(self):
        m=Model(9);X,Y=batch(table(("inc0",)),np.random.default_rng(7),16)
        g,_,_=m.calc(X,Y,True);k=(0,0);eps=.001;w=m.w[0];orig=w[k]
        w[k]=orig+eps;plus=m.calc(X,Y)[1];w[k]=orig-eps;minus=m.calc(X,Y)[1];w[k]=orig
        self.assertAlmostEqual(float(g[0][k]),(plus-minus)/(2*eps),delta=.001)
    def test_probe_isolation(self):
        m=Model(1);before=[x.copy() for x in m.w];l=Ledger()
        probe(m,list(self.pools[1].values())[:1],1,l)
        self.assertTrue(all(np.array_equal(a,b) for a,b in zip(before,m.w)))
        self.assertEqual(l.train_examples,16*16);self.assertEqual(l.eval_examples,4*64)
    def test_budget(self):
        a=one(3,1,self.pools,1,1,"adaptive")
        b=one(3,1,self.pools,1,1,"fixed_compute",[a["compute"]["units"]])
        self.assertLess(a["compute"]["units"]-b["compute"]["units"],48)
        self.assertGreaterEqual(a["compute"]["units"],b["compute"]["units"])
if __name__=="__main__":unittest.main()
