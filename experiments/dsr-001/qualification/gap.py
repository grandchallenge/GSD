"""Paired development ablations. Rows follow the original sorted digest order."""
from qualify import np, universe, split, STATES
from pathlib import Path
import json
from collections import Counter

def study(root):
    train,dev,_=universe()
    base=np.stack([t for _,t in train.values()])
    pairs=np.unique(base[:,base].reshape(-1,64),axis=0)
    rng=np.random.default_rng(98761)
    null=np.vstack([base,np.stack([rng.permutation(64) for _ in range(len(pairs)-len(base))])])
    arrays={n:np.load(root/f'{n}.npy').reshape(len(dev),16,3,4) for n in (1500,3000)}
    rows=[]
    for i,(_,(_,t)) in enumerate(sorted(dev.items())):
        a,b=split(41000+i)
        a=a[:4]
        y=t[b]
        def candidates(bank):
            v=(bank[:,a]==t[a]).sum(1)
            return bank[v==v.max()][:,b]
        def vote(c):
            return np.array([np.bincount(col).argmax() for col in c.T])
        c=candidates(pairs)
        assert (pairs[:,a]==t[a]).all(1).any()
        def hits(x):return int((x==y).sum())
        r=dict(unique=int(len(c)==1),queries=16,base_first=hits(candidates(base)[0]),
               base_vote=hits(vote(candidates(base))),null_vote=hits(vote(candidates(null))),
               pair_first=hits(c[0]),pair_vote=hits(vote(c)),unanimous=int((c==c[0]).all(0).sum()))
        # Fit each output separately, dropping the common transformation constraint.
        independent=[]
        for k in range(3):
            single=STATES[pairs[:,a],k]
            keep=(single==STATES[t[a],k]).all(1)
            independent.append(vote(STATES[pairs[keep][:,b],k]))
        r['independent_outputs']=hits(np.stack(independent,1)@np.array([16,4,1]))
        for n,z in arrays.items():
            score=sum(z[i,:,k][:,STATES[:,k]] for k in range(3))
            guess=z[i].argmax(-1)@np.array([16,4,1])
            feasible=(guess==c).any(0)
            best=c[score[np.arange(16),c].argmax(0),np.arange(16)]
            assert np.all(feasible | (guess!=y))
            r.update({f'{n}_raw':hits(guess),f'{n}_infeasible':int((~feasible).sum()),
                      f'{n}_feasible_wrong':int((feasible & (guess!=y)).sum()),
                      f'{n}_constrained':hits(best),f'{n}_unanimous_wrong':int(((guess!=y)&(c==c[0]).all(0)).sum())})
        rows.append(r)
    def group(data):
        total=Counter()
        for r in data:total.update(r)
        return dict(tasks=len(data),**total)
    result={k:group([r for r in rows if v is None or r['unique']==v]) for k,v in [('all',None),('unique',1),('ambiguous',0)]}
    assert abs(result['all']['pair_vote']/25568-.9001877346683355)<1e-10
    for n in arrays:
        assert result['all'][f'{n}_raw']==json.loads((root/f'{n}.json').read_text())['development']['correct']
    return result
if __name__=='__main__':print(json.dumps(study(Path.home()/'dsr-gap-01'),indent=2))

