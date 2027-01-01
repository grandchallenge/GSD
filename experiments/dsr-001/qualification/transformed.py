"""Post hoc capacity diagnostic. Feed candidate predicates a transformed input."""
from sampled import *

def expanded():
    # Generic single-coordinate increments, additions and equality-controlled updates.
    masks=[]
    for i in range(3):
        j,k=[v for v in range(3) if v!=i]
        for shift in (1,X[:,j],X[:,k],(X[:,j]==X[:,k]).astype(int)):
            z=X.copy()
            z[:,i]=(z[:,i]+shift)%4
            for h in (j,k):
                mask=z[:,i]==z[:,h]
                if not any(np.array_equal(mask,m) for m in masks):
                    masks.append(mask)
    # Newly enabled conditional increment of any affine output.
    base=features()
    return np.vstack([base]+[(base[:256]+m)%4 for m in masks])

def run():
    train,dev,_=universe()
    tasks=np.stack([t for _,(_,t) in sorted(dev.items())])
    base=np.stack([t for _,t in train.values()])
    outside=stress(closure(base))
    h=expanded()
    failures={}
    for title,basis in [('original',features()),('expanded',h)]:
        failures[title]=[p for p,t in train.values() if not all(
            (basis==y).all(1).any() for y in X[t].T)]
    rows=[]
    for seed in range(101,106):
        rng=np.random.default_rng(seed)
        perm=np.stack([rng.permutation(64) for _ in base])
        for n in (8,16,32):
            u=perm[:,:n]
            learned=learn(u,np.take_along_axis(base,u,axis=1),h)
            library=closure(learned)
            rows.append(dict(seed=seed,n=n,exact=int((learned==base).all(1).sum()),
                             dev=evaluate(learned,library,tasks,41000),
                             stress=evaluate(learned,library,outside,81000)))
    return dict(failures=failures,rows=rows)
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
