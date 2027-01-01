"""Sample-limited operator learning. Only the evaluator sees full training tables."""
import json
from itertools import product, combinations
import numpy as np
from qualify import STATES as X, split, universe
from worlds import OPS, table, encode

def features():
    linear = np.array(list(product(range(4), repeat=4))) @ np.c_[X, np.ones(64,int)].T
    offsets = [np.zeros(64,int)] + [k*(X[:,i]==X[:,j])
               for i,j in combinations(range(3),2) for k in (1,2,3)]
    return np.vstack([(linear+d)%4 for d in offsets]).astype('uint8')

def learn(indices, labels, basis):
    bank = []
    for u, y in zip(indices, labels):
        if basis is None:
            pred = np.arange(64)
        else:
            scores = (basis[:,u,None] == X[y]).sum(1)
            pred = encode(basis[scores.argmax(0)].T)
        pred[u] = y
        bank.append(pred)
    return np.stack(bank)

def closure(bank):
    return np.unique(bank[:,bank].reshape(-1,64),axis=0)

def stress(exact):
    seen = {row.tobytes() for row in exact}
    rows = []
    for p in product(OPS,repeat=5):
        t = table(p)
        if t.tobytes() not in seen:
            rows.append(t)
            seen.add(t.tobytes())
            if len(rows)==256:
                return np.stack(rows)
    raise ValueError('insufficient stress cases')

def evaluate(bank, library, tasks, seed):
    known = {r.tobytes() for r in library}
    count = dict(tasks=len(tasks), queries=len(tasks)*16, covered=0, empty=0,
                 single=0, false_single=0, forced=0, false_forced=0, hits=0,
                 nearest_hits=0, covered_hits=0)
    for i,t in enumerate(tasks):
        a,b = split(seed+i)
        u = a[:4]
        idx = (bank[:,u]==t[u]).sum(1).argmax()
        count['nearest_hits'] += int((bank[idx,b]==t[b]).sum())
        keep = (library[:,u]==t[u]).all(1)
        c = library[keep][:,b]
        covered = t.tobytes() in known
        count['covered'] += int(covered)
        if not len(c):
            assert not covered
            count['empty'] += 1
            continue
        count['single'] += int(len(c)==1)
        count['false_single'] += int(len(c)==1 and not covered)
        forced = (c==c[0]).all(0)
        pred = np.array([np.bincount(col).argmax() for col in c.T])
        ok = pred==t[b]
        assert not covered or ok[forced].all()
        count['forced'] += int(forced.sum())
        count['false_forced'] += int((forced & ~ok).sum())
        count['hits'] += int(ok.sum())
        count['covered_hits'] += int(covered)*int(ok.sum())
    return count

def main():
    train,dev,_ = universe()
    base = np.stack([t for _,t in train.values()])
    tasks = np.stack([t for _,(_,t) in sorted(dev.items())])
    exact = closure(base)
    outside = stress(exact)
    basis = features()
    rows = []
    def measure(bank):
        library = closure(bank)
        return dict(size=len(library),exact_maps=int((bank==base).all(1).sum()),
                    pair_correct=int((bank[:,bank]==base[:,base]).sum()),
                    dev=evaluate(bank,library,tasks,41000),
                    stress=evaluate(bank,library,outside,81000))
    oracle = measure(base)
    assert oracle['dev']['hits']==23016 and oracle['stress']['covered']==0
    for seed in range(101,106):
        rng = np.random.default_rng(seed)
        perm = np.stack([rng.permutation(64) for _ in base])
        for n in (4,8,16,32):
            u = perm[:,:n]
            labels = np.take_along_axis(base,u,axis=1)
            for name,h in [('memory',None),('affine',basis[:256]),('equality',basis)]:
                bank = learn(u,labels,h)
                assert np.array_equal(np.take_along_axis(bank,u,axis=1),labels)
                rows.append(dict(seed=seed,n=n,model=name,
                    unseen_hits=int((bank==base).sum()-n*len(base)),**measure(bank)))
    return dict(oracle=oracle,rows=rows)
if __name__=='__main__':
    print(json.dumps(main(),sort_keys=True,separators=(',',':')))
