"""Residual-triggered reuse of frozen, independently estimated maps."""
from sampled import features, X, encode, universe, closure, stress, evaluate
import numpy as np
import json

def fit(u,y,h):
    scores=(h[:,u,None]==X[y]).sum(1)
    return encode(h[scores.argmax(0)].T)

def search(bank,pairs,u,y,order):
    # First-success search. Later candidates are never evaluated after success.
    cost=0
    for i,j in pairs:
        for k in order:
            cost+=1
            if bank[j,bank[i,u[k]]]!=y[k]:
                break
        else:
            return cost,(int(i),int(j)),bank[j,bank[i]]
    return cost,None,None

def trial(seed,truth,h,dev,outside):
    rng=np.random.default_rng(seed)
    truth=truth[rng.permutation(len(truth))]
    ix=np.stack([rng.permutation(64) for t in truth])
    u=ix[:,:24]
    labels=np.take_along_axis(truth,u,axis=1)
    base=np.stack([fit(a[:16],b[:16],h) for a,b in zip(u,labels)])
    errors=np.take_along_axis(base,u,axis=1)!=labels
    donors=np.flatnonzero(~errors.any(1))
    flagged=np.flatnonzero(errors[:,:16].any(1))
    assert not set(donors)&set(flagged)
    banks={k:base.copy() for k in ('baseline','full','random','failed')}
    records=[]
    for t in flagged:
        pairs=np.array([(i,j) for i in donors for j in donors])
        rng.shuffle(pairs)
        order=rng.permutation(16)
        first=order[np.argsort(~errors[t,order],kind='stable')]
        valid=np.arange(16,24)
        a=np.r_[order,valid]; b=np.r_[first,valid]
        cr,pr,r=search(base,pairs,u[t],labels[t],a)
        cf,pf,f=search(base,pairs,u[t],labels[t],b)
        assert pr==pf
        cap=len(pairs)
        if pf is not None:
            banks['full'][t]=f
            if cr<=cap:banks['random'][t]=r
            if cf<=cap:banks['failed'][t]=f
        shuffled=np.stack([rng.permutation(row) for row in base])
        _,ps,_=search(shuffled,pairs,u[t],labels[t],b)
        changed=truth[t].copy()
        v,w=rng.choice(64,2,replace=False)
        changed[v],changed[w]=changed[w],changed[v]
        assert not np.array_equal(changed,truth[t])
        _,pn,n=search(base,pairs,u[t],changed[u[t]],b)
        records.append(dict(target=int(t),cap=cap,random_cost=cr,failed_cost=cf,pair=pf,
            exact=np.array_equal(f,truth[t]),true_donors=bool(pf and all(np.array_equal(base[i],truth[i]) for i in pf)),
            shuffled=ps is not None,near_accept=pn is not None,near_wrong=pn is not None and not np.array_equal(n,changed),
            change_visible=bool(v in u[t] or w in u[t])))
    # Full tables enter scoring only. No repairs are fed back.
    def score(bank):
        lib=closure(bank)
        return dict(exact=int((bank==truth).all(1).sum()),
            heldout=int((np.take_along_axis(bank,ix[:,24:],1)==np.take_along_axis(truth,ix[:,24:],1)).sum()),
            dev=evaluate(bank,lib,dev,41000),outside=evaluate(bank,lib,outside,81000))
    missing=[i for i,t in enumerate(truth) if not all((h==v).all(1).any() for v in X[t].T)]
    return dict(seed=seed,missing=missing,donors=len(donors),records=records,
                arms={k:score(bank) for k,bank in banks.items()})

def main():
    tr,dev,_=universe()
    truth=np.stack([t for _,t in tr.values()])
    tasks=np.stack([t for _,(_,t) in sorted(dev.items())])
    outside=stress(closure(truth))
    return [trial(seed,truth,features(),tasks,outside) for seed in range(701,711)]
if __name__=='__main__':print(json.dumps(main(),sort_keys=True,separators=(',',':')))
