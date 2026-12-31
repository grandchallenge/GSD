"""Reconstruct archived evaluation from the pinned source. No terminal fitting."""
import json, sys, zipfile
from pathlib import Path
import numpy as np
old=Path(__file__).resolve().parent.parent/'wp01-wp03'

sys.path.insert(0,str(old))
from worlds import STATES, encode, universe, signature
from run import K, choose_dev

def episodes(rng,n):
    return np.stack([rng.choice(64,5,replace=False) for _ in range(n)])

def audit():
    pool=universe()[2]
    out={}
    with zipfile.ZipFile(old/'evidence/full-traces.zip') as archive:
        for name in ('pilot','cheap'):
            runs=json.loads(archive.read(name+'.json'))['runs']
            rows=[]
            for r in runs[::3]:
                seed=r['seed']
                tasks=choose_dev(pool,np.random.default_rng(3000+seed),12)
                assert [signature(t) for p,t in tasks]==r['blind_ids']
                rng=np.random.default_rng(400000+seed)
                counts=np.zeros((4,3),dtype=int)
                for p,t in tasks:
                    q=episodes(rng,64)[:,-1]
                    labels={}; seen=set()
                    for k in range(17):
                        if k in K:
                            # Ignore test demonstrations. Copy the input on a cache miss.
                            pred=[labels.get(int(i),int(i)) for i in q]
                            counts[K.index(k)]+=[sum(i in labels for i in q),
                               sum(i in seen for i in q),sum(pred==t[q])]
                        if k<16:
                            support=episodes(rng,16)
                            labels.update((int(i),int(t[i])) for i in support[:,-1])
                            seen.update(support.ravel())
                rows.append(dict(seed=seed,counts=counts.tolist(),n=768))
            means=np.sum([r['counts'] for r in rows],axis=0)/(768*len(rows))
            out[name]=dict(rows=rows,steps=K,prior_target_fraction=means[:,0].tolist(),
                prior_any_label_fraction=means[:,1].tolist(),lookup_accuracy=means[:,2].tolist(),
                fixed_compute_accuracy=np.mean([r['blind']['accuracy_curve'] for r in runs if r['mode']=='fixed_compute'],axis=0).tolist())
    return out
if __name__=='__main__':print(json.dumps(audit(),indent=2))
