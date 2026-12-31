"""Second exploratory intervention: cheaper probes, branch reuse, fresh paired seeds."""
import argparse, json, time, platform
from pathlib import Path
import numpy as np
from worlds import universe,batch,signature
from learner import Model,Ledger
from run import probe,train,one,choose_dev,BATCH

def run(seed, rounds, pools, dev_n, blind_n):
    tr,de,bl=pools;ids=list(tr); rng=np.random.default_rng(91000+seed)
    dev=choose_dev(de,np.random.default_rng(92000+seed),dev_n)
    blind=choose_dev(bl,np.random.default_rng(3000+seed),blind_n)
    m=Model(seed); l=Ledger(); history=[]; start=time.process_time()
    # Fixed schedule, one rotating dev task per round. Candidate and reference see
    # common exact query/support episodes; only candidate-side training is committed.
    for r in range(rounds):
        choices=[ids[i] for i in rng.choice(len(ids),3,replace=False)]
        t=dev[r%len(dev)][1]
        prng=np.random.default_rng(93000+seed*1000+r)
        query=batch(t,prng,32); support=batch(t,prng,16)
        models=[]; scores=[]
        for s in choices:
            c=m.clone(); train(c,tr[s],94000+seed*1000+r,l,4)
            trial=c.clone()
            a0,n0=trial.score(*query,l);trial.step(*support,l);a1,n1=trial.score(*query,l)
            models.append(c);scores.append({"id":s,"auc01":(a0+a1)/2,"nll01":(n0+n1)/2})
        # Primary selection this exploratory tranche: smooth short-horizon NLL.
        # 20% forced exploration. First branch is a random matched reference.
        k=0 if rng.random()<.2 else min(range(3),key=lambda i:scores[i]["nll01"])
        m=models[k]
        history.append({"round":r,"units":l.units,"persistent_steps":4*(r+1),
                        "chosen":k,"branches":scores})
    l.cpu_seconds=time.process_time()-start; test=Ledger()
    return {"seed":seed,"mode":"cheap","history":history,"compute":vars(l)|{"units":l.units},
            "persistent_steps":4*rounds,"blind":probe(m,blind,400000+seed,test),
            "blind_eval_compute":vars(test)|{"units":test.units},
            "dev_ids":[signature(t) for _,t in dev],"blind_ids":[signature(t) for _,t in blind]}
def main():
    p=argparse.ArgumentParser();p.add_argument("--rounds",type=int,default=96)
    p.add_argument("--seeds",type=int,nargs="+",default=[71,83,97]);p.add_argument("--dev",type=int,default=12)
    p.add_argument("--blind",type=int,default=12);p.add_argument("--out",default="evidence/cheap.json");a=p.parse_args()
    pools=universe();out=Path(a.out);out.parent.mkdir(exist_ok=True); reports=[];start=time.time()
    for s in a.seeds:
        r=run(s,a.rounds,pools,a.dev,a.blind);reports.append(r)
        for mode in ("fixed_compute","fixed_exposure"):
            reports.append(one(s,a.rounds,pools,a.dev,a.blind,mode,[h["units"] for h in r["history"]]))
        print(s,[(v["mode"],round(v["blind"]["auc"],4),v["compute"]["units"]) for v in reports[-3:]],flush=True)
        tmp=out.with_suffix(".tmp")
        tmp.write_text(json.dumps({"config":vars(a),"pools":[len(p) for p in pools],"runs":reports,
               "runtime_seconds":time.time()-start,"python":platform.python_version(),"numpy":np.__version__,
               "status":"COMPLETE" if len(reports)==3*len(a.seeds) else "PARTIAL"},indent=2));tmp.replace(out)
if __name__=="__main__":main()
