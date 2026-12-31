"""Post-lock diagnostic only. Enumerate compositions using the training bank alone."""
from qualify import universe, np, split
def challenge():
    train,dev,_=universe()
    b=np.stack([t for _,t in train.values()])
    # Compose two training functions. Keep each distinct mapping once.
    library=np.unique(b[:,b].reshape(-1,64),axis=0)
    rows=[]
    for i,(_,(_,t)) in enumerate(sorted(dev.items())):
        a,q=split(41000+i)
        matching=library
        acc=[]
        for n in (4,8,20,48):
            matching=matching[(matching[:,a[:n]]==t[a[:n]]).all(1)]
            if not len(matching):raise ValueError("training closure did not cover target")
            preds=matching[:,q]
            guess=np.array([np.bincount(col).argmax() for col in preds.T])
            acc.append([int((guess==t[q]).sum()),int(len(matching)==1)])
        rows.append(acc)
    m=np.mean(rows,0)
    return dict(library_size=len(library),tasks=len(rows),whole_accuracy=(m[:,0]/16).tolist(),
                unique_consistent_fraction=m[:,1].tolist())
if __name__=='__main__':
    import json
    print(json.dumps(challenge(),indent=2))
