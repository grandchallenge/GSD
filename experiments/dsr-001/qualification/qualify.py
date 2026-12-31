"""Development-only qualification. No new terminal sampling or access to task source by predictors."""
import numpy as np
import json
from audit import universe, STATES, signature

def split(seed):
    p=np.random.default_rng(seed).permutation(64)
    return p[:48],p[48:]

def predict(x,y,q):
    # For each output choose the best fitting input coordinate plus offset mod 4.
    src=np.repeat(np.arange(3),4)
    delta=np.tile(np.arange(4),3)
    votes=((x[:,src]+delta)%4)[:,:,None]==y[:,None,:]
    best=votes.sum(0).argmax(0)
    return (q[:,src[best]]+delta[best])%4

def evaluate():
    train,dev,_=universe()
    bank=np.stack([t for _,t in train.values()])
    rows=[]
    for i,(s,(_,t)) in enumerate(sorted(dev.items())):
        a,b=split(41000+i)
        assert not set(a)&set(b)
        target=STATES[t[b]]
        def hits(pred):return int((pred==target).all(1).sum())
        row={'task':s,'copy':hits(STATES[b]),'curves':[]}
        for n in (4,8,20,48):
            u=a[:n]; x=STATES[u]; y=STATES[t[u]]
            nearest=(bank[:,u]==t[u]).sum(1).argmax()
            row['curves'].append([hits(predict(x,y,STATES[b])),hits(predict(x,np.roll(y,1,0),STATES[b])),
                                  hits(STATES[bank[nearest,b]])])
        rows.append(row)
    return dict(tasks=len(rows),queries_per_task=16,support_sizes=[4,8,20,48],
                columns=['coordinate_plus_offset','mispaired_labels','nearest_training_table'],
                copy=np.mean([r['copy'] for r in rows])/16,
                accuracy=(np.mean([r['curves'] for r in rows],axis=0)/16).tolist())
if __name__=='__main__':print(json.dumps(evaluate(),indent=2))
