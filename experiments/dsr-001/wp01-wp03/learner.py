"""Small fixed-representation neural learner and transparent compute ledger."""
import numpy as np
from dataclasses import dataclass
@dataclass
class Ledger:
    train_examples:int=0
    eval_examples:int=0
    gradient_examples:int=0
    cpu_seconds:float=0.
    @property
    def units(self):
        # Dense-layer MAC proxy: backward+forward = 3 forward-equivalent examples.
        # Exact counts for examples, not FLOPs or end-to-end time.
        return 3*(self.train_examples+self.gradient_examples)+self.eval_examples

class Model:
    def __init__(self,seed,dim=108,hidden=96):
        rng=np.random.default_rng(seed)
        self.w=[(rng.standard_normal((dim,hidden))*np.sqrt(2/dim)).astype('f'),
                np.zeros(hidden,'f'),
                (rng.standard_normal((hidden,12))*np.sqrt(2/hidden)).astype('f'),
                np.zeros(12,'f')]
    def clone(self):
        m=object.__new__(Model); m.w=[a.copy() for a in self.w]; return m
    def calc(self,X,Y,gradient=False):
        W,b,V,c=self.w
        z=X@W+b; h=np.maximum(z,0)
        logits=(h@V+c).reshape(-1,3,4)
        p=np.exp(logits-logits.max(axis=2,keepdims=True)); p/=p.sum(axis=2,keepdims=True)
        i=np.arange(len(X))[:,None]; j=np.arange(3)[None,:]
        nll=float(-np.log(np.maximum(p[i,j,Y],1e-30)).mean())
        acc=float((p.argmax(2)==Y).all(1).mean())
        if not gradient:return acc,nll
        p[i,j,Y]-=1; d=p.reshape(-1,12)/(3*len(X))
        dh=d@V.T*(z>0)
        return [X.T@dh,dh.sum(0),h.T@d,d.sum(0)],acc,nll
    def step(self,X,Y,ledger,lr=.15):
        g,_,_=self.calc(X,Y,True)
        for w,d in zip(self.w,g):w-=lr*d
        ledger.train_examples+=len(X)
    def score(self,X,Y,ledger):
        ledger.eval_examples+=len(X)
        return self.calc(X,Y)
    def grad(self,X,Y,ledger):
        ledger.gradient_examples+=len(X)
        return self.calc(X,Y,True)[0]
