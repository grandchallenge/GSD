"""Post hoc equal-label refit and independent replay of selected pairs."""
from relation import *
from pathlib import Path

def check():
    tr,dev,_=universe()
    truth=np.stack([t for _,t in tr.values()])
    names=[p for p,t in tr.values()]
    tasks=np.stack([t for _,(_,t) in sorted(dev.items())])
    data=json.loads(Path(__file__).with_name('relation.json').read_text())
    h=features()
    out=[]
    for s in data:
        rng=np.random.default_rng(s['seed'])
        order=rng.permutation(len(truth))
        tables=truth[order]
        ix=np.stack([rng.permutation(64) for _ in tables])
        def estimate(n):
            return np.stack([fit(a[:n],t[a[:n]],h) for a,t in zip(ix,tables)])
        base=estimate(16)
        refit=estimate(24)
        repaired=base.copy()
        for row in s['records']:
            t=row['target']
            i,j=row['pair']
            assert i!=t and j!=t
            assert all(np.array_equal(base[k,ix[k,:24]],tables[k,ix[k,:24]]) for k in (i,j))
            assert not np.array_equal(base[t,ix[t,:16]],tables[t,ix[t,:16]])
            repaired[t]=[base[j,base[i,x]] for x in range(64)]
            assert np.array_equal(repaired[t],tables[t])
            if s['seed']==701:print(names[order[t]],names[order[i]],names[order[j]])
        assert evaluate(repaired,closure(repaired),tasks,41000)==s['arms']['full']['dev']
        out.append(dict(seed=s['seed'],exact=int((refit==tables).all(1).sum()),
                       dev=evaluate(refit,closure(refit),tasks,41000)))
    return out
if __name__=='__main__':
    r=check()
    print(np.mean([x['dev']['hits']/255.68 for x in r]),[x['exact'] for x in r])
    Path('relation_refit.json').write_text(json.dumps(r,sort_keys=True)+'\n')
