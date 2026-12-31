"""WP01–03 bounded pilot. All compute on selected machine, not GitHub Actions."""
import argparse, json, time, os, hashlib, platform
from pathlib import Path
import numpy as np
from worlds import universe,batch,signature
from learner import Model,Ledger
K=(0,1,4,16)
BATCH=16
# Each probe has disjoint support/query episode generation seeds; no probe is retained.
def probe(model, tasks, seed, ledger):
    rng=np.random.default_rng(seed); curves=[]; losses=[]
    for _,t in tasks:
        m=model.clone(); query=batch(t,rng,64); a=[]; l=[]
        for k in range(K[-1]+1):
            if k in K:
                v,w=m.score(*query,ledger); a.append(v); l.append(w)
            if k<K[-1]:m.step(*batch(t,rng,BATCH),ledger)
        curves.append(a); losses.append(l)
    return {"auc":float(np.mean(curves)), "accuracy_curve":np.mean(curves,0).tolist(),
            "nll":float(np.mean(losses)), "nll_curve":np.mean(losses,0).tolist()}
def train(model, task, seed, ledger, steps):
    rng=np.random.default_rng(seed)
    for _ in range(steps):model.step(*batch(task[1],rng,BATCH),ledger)
def flatten(g):return np.concatenate([x.ravel() for x in g])
def choose_dev(pool,rng,n):
    ids=list(pool); return [pool[ids[i]] for i in rng.choice(len(ids),n,replace=False)]
def one(seed, rounds, pools, dev_n, blind_n, mode, budget_schedule=None):
    train_pool,dev_pool,blind_pool=pools
    ids=list(train_pool); id_set=set(ids); rng=np.random.default_rng(1000+seed)
    eval_rng=np.random.default_rng(2000+seed)
    dev=choose_dev(dev_pool,eval_rng,dev_n)
    # Blind tasks used only in terminal evaluation below.
    blind=choose_dev(blind_pool,np.random.default_rng(3000+seed),blind_n)
    m=Model(seed); ledger=Ledger(); start=time.process_time()
    history=[]; archive={}; persistent_steps=0
    if mode=="adaptive":
        for r in range(rounds):
            # common data and probe seeds across arms; candidate branch restores state.
            training_seed=100000+seed*1000+r
            probe_seed=200000+seed*1000+r
            ref=ids[int(rng.integers(len(ids)))]
            # Fresh global candidates plus archive-biased mutations (semantic dedup).
            cand={ref}
            while len(cand)<8:
                if archive and rng.random()<.5:
                    p=list(train_pool[max(archive,key=archive.get)][0])
                    from worlds import OPS,table
                    p[int(rng.integers(len(p)))]=OPS[int(rng.integers(len(OPS)))]
                    s=signature(table(p))
                    if s in id_set:cand.add(s)
                else:cand.add(ids[int(rng.integers(len(ids)))])
            cand=sorted(cand-{ref})
            # cheap signed alignment to development query loss (no persistent update).
            dg=[]
            for _,t in dev:
                X,Y=batch(t,np.random.default_rng(probe_seed),BATCH)
                dg.append(flatten(m.grad(X,Y,ledger)))
            g_dev=np.mean(dg,axis=0)
            scores={}
            for s in cand:
                X,Y=batch(train_pool[s][1],np.random.default_rng(training_seed),BATCH)
                scores[s]=float(flatten(m.grad(X,Y,ledger))@g_dev)
            ranked=sorted(cand,key=lambda s:(-scores[s],s))
            shortlist=ranked[:2]+[ranked[2+int(rng.integers(len(ranked)-2))]]
            # Full reference and 3 candidate trials, same local training and probe budget.
            def trial(s):
                copy=m.clone(); train(copy,train_pool[s],training_seed,ledger,4)
                return probe(copy,dev,probe_seed,ledger)
            ref_v=trial(ref); trials={s:trial(s) for s in shortlist}
            # exact accuracy primary; query NLL tie-break, both on dev only.
            best=max(shortlist+[ref],key=lambda s:((trials.get(s,ref_v)["auc"]-ref_v["auc"]),
                        -(trials.get(s,ref_v)["nll"]-ref_v["nll"]),s))
            for s,v in trials.items(): archive[s]=v["auc"]-ref_v["auc"]
            u=rng.random()
            selected=(ref if u<.2 else (sorted(archive)[int(rng.integers(len(archive)))] if u<.3 else best))
            train(m,train_pool[selected],training_seed,ledger,4);persistent_steps+=4
            history.append({"round":r,"reference":ref,"reference_value":ref_v,
                "candidates":[{"id":s,"proxy":scores[s],"value":v,"reward":v["auc"]-ref_v["auc"]}
                              for s,v in trials.items()],
                "selected":selected,"best":best,"units":ledger.units,"persistent_steps":persistent_steps})
    else:
        if mode=="fixed_compute":
            # Spend the same charged dense-model work units on ordinary SGD.
            # Each round's allowable cumulative work is based on adaptive trace.
            targets=budget_schedule
        else: targets=[(i+1)*4*3*BATCH for i in range(rounds)]
        for r,target in enumerate(targets):
            while ledger.units+3*BATCH<=target:
                s=ids[int(rng.integers(len(ids)))]
                train(m,train_pool[s],int(rng.integers(2**32)),ledger,1);persistent_steps+=1
            history.append({"round":r,"units":ledger.units,"persistent_steps":persistent_steps})
    ledger.cpu_seconds=time.process_time()-start
    # Terminal blind measurement isolated: same tasks, seed and adaptation budgets.
    testledger=Ledger()
    blind_result=probe(m,blind,400000+seed,testledger)
    return {"seed":seed,"mode":mode,"history":history,"compute":vars(ledger)|{"units":ledger.units},
        "blind":blind_result,"blind_eval_compute":vars(testledger)|{"units":testledger.units},
        "persistent_steps":persistent_steps,"dev_ids":[signature(t) for _,t in dev],
        "blind_ids":[signature(t) for _,t in blind]}
def main():
    p=argparse.ArgumentParser();p.add_argument("--rounds",type=int,default=12)
    p.add_argument("--seeds",type=int,nargs="+",default=[17,29,43])
    p.add_argument("--dev",type=int,default=3);p.add_argument("--blind",type=int,default=12)
    p.add_argument("--out",default="evidence/pilot.json");a=p.parse_args()
    start=time.time(); pools=universe(); reports=[]
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        r=one(seed,a.rounds,pools,a.dev,a.blind,"adaptive");reports.append(r)
        reports.append(one(seed,a.rounds,pools,a.dev,a.blind,"fixed_compute",[h["units"] for h in r["history"]]))
        reports.append(one(seed,a.rounds,pools,a.dev,a.blind,"fixed_exposure"))
        print(seed,[(v["mode"],round(v["blind"]["auc"],4),v["compute"]["units"]) for v in reports[-3:]],flush=True)
        # atomic partial evidence: completed seeds recoverable, no implicit rerun
        record={"config":vars(a),"pools":[len(p) for p in pools],"runs":reports,
                "runtime_seconds":time.time()-start,"python":platform.python_version(),"numpy":np.__version__,
                "status":"COMPLETE" if len(reports)==3*len(a.seeds) else "PARTIAL"}
        tmp=out.with_suffix(".tmp");tmp.write_text(json.dumps(record,indent=2));tmp.replace(out)
if __name__=="__main__":main()
