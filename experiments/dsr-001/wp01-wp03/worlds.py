"""Finite executable worlds; exact truth-table identity prevents semantic split leakage."""
from itertools import product
import numpy as np
import hashlib

Q, N = 4, 3
STATES = np.array(list(product(range(Q), repeat=N)), dtype=np.int64)
OPS = ("swap01","swap12","rot","inc0","inc1","inc2","add01","add12","if01","if12")
def scalar(op, x):
    a,b,c = map(int,x)
    if op=="swap01": return (b,a,c)
    if op=="swap12": return (a,c,b)
    if op=="rot": return (b,c,a)
    if op=="inc0": return ((a+1)%Q,b,c)
    if op=="inc1": return (a,(b+1)%Q,c)
    if op=="inc2": return (a,b,(c+1)%Q)
    if op=="add01": return ((a+b)%Q,b,c)
    if op=="add12": return (a,(b+c)%Q,c)
    if op=="if01": return (a,b,(c+1)%Q) if a==b else (a,b,c)
    if op=="if12": return ((a+1)%Q,b,c) if b==c else (a,b,c)
    raise ValueError(op)
def encode(x):
    return np.asarray(x) @ np.array([Q**2,Q,1])
TABLES = {op:encode(np.array([scalar(op,x) for x in STATES])) for op in OPS}
def table(program):
    t=np.arange(len(STATES))
    for op in program: t=TABLES[op][t]
    return t
def direct(program,x):
    for op in program: x=scalar(op,x)
    return x
def signature(t):
    return hashlib.sha256(np.asarray(t,dtype=np.uint8).tobytes()).hexdigest()
def universe():
    # Exhaustively collect short programs, then distinct longer semantics.
    pools = [dict(),dict(),dict()]
    seen=set()
    for depth in range(1,5):
        for p in product(OPS,repeat=depth):
            t=table(p); s=signature(t)
            if s in seen: continue
            seen.add(s)
            # Longer programs assigned by hash; never share truth tables.
            split=0 if depth<=2 else 1+(int(s[:8],16)%2)
            pools[split][s]=(p,t)
    return pools
def batch(t, rng, size, demos=4):
    # Independent episodes: four disjoint support states and a query;
    # output labels exist only in the targets, not in predictors.
    idx=np.stack([rng.choice(len(STATES),demos+1,replace=False) for _ in range(size)])
    s=idx[:,:demos]; q=idx[:,demos]
    sym = np.concatenate([STATES[s],STATES[t[s]]],axis=2).reshape(size,-1)
    sym = np.concatenate([sym,STATES[q]],axis=1)
    X=np.eye(Q,dtype=np.float32)[sym].reshape(size,-1)
    return X, STATES[t[q]]
