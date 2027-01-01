import json
import numpy as np
from pathlib import Path

def report():
    d=json.loads(Path(__file__).with_name('sampled.json').read_text())
    print('oracle',d['oracle'])
    print('n model unseen exactMaps pair coverage nearest vote min max empty single falseSingle forcedWrongRate stressVote stressEmpty')
    for n in (4,8,16,32):
        for model in ('memory','affine','equality'):
            rows=[r for r in d['rows'] if r['n']==n and r['model']==model]
            assert [r['seed'] for r in rows]==list(range(101,106))
            dev=[r['dev'] for r in rows]
            stress=[r['stress'] for r in rows]
            scores=[r['hits']/r['queries'] for r in dev]
            def avg(rs,k,den):return np.mean([r[k] for r in rs])/den
            values=[avg(rows,'unseen_hits',81*(64-n)),avg(rows,'exact_maps',81),
                    avg(rows,'pair_correct',81**2*64),avg(dev,'covered',1598),
                    avg(dev,'nearest_hits',25568),np.mean(scores),min(scores),max(scores),
                    avg(dev,'empty',1598),avg(dev,'single',1598),avg(dev,'false_single',1598),
                    sum(r['false_forced'] for r in dev)/max(1,sum(r['forced'] for r in dev)),
                    avg(stress,'hits',4096),avg(stress,'empty',256)]
            print(n,model,*[round(100*v,2) for v in values])
if __name__=='__main__':report()
