import json
from pathlib import Path
import numpy as np
def summary():
    result={}
    for f in ("pilot","cheap"):
        d=json.loads(Path(f"evidence/{f}.json").read_text())
        assert d["status"]=="COMPLETE"
        runs=d["runs"];modes=list(dict.fromkeys(r["mode"] for r in runs));out={}
        for mode in modes:
            group=[r for r in runs if r["mode"]==mode]
            out[mode]={"auc":[r["blind"]["auc"] for r in group],"mean_auc":float(np.mean([r["blind"]["auc"] for r in group])),
                       "nll":[r["blind"]["nll"] for r in group],"units":[r["compute"]["units"] for r in group],
                       "cpu_seconds":[r["compute"]["cpu_seconds"] for r in group],"persistent_steps":[r["persistent_steps"] for r in group]}
        a,b,c=[out[m] for m in modes]
        out["paired_vs_compute"]=(np.array(a["auc"])-b["auc"]).tolist()
        out["paired_vs_exposure"]=(np.array(a["auc"])-c["auc"]).tolist()
        if f=="pilot":
            allc=[c for r in runs if r["mode"]=="adaptive" for h in r["history"] for c in h["candidates"]]
            out["screen_proxy_reward_pearson"]=float(np.corrcoef([c["proxy"] for c in allc],[c["reward"] for c in allc])[0,1])
            out["positive_rewards"]=[sum(c["reward"]>0 for c in allc),len(allc)]
        result[f]=out
    return result
if __name__=="__main__":
    data=summary();Path("evidence/summary.json").write_text(json.dumps(data,indent=2)+"\n");print(json.dumps(data,indent=2))
