import json
from pathlib import Path
import numpy as np
def report(data):
    r=[x for s in data for x in s['records']]
    print('flagged, missing, true positive',len(r),sum(len(s['missing']) for s in data),
          sum(x['target'] in s['missing'] for s in data for x in s['records']))
    for k in ('pair','exact','true_donors','shuffled','near_accept','near_wrong','change_visible','random_cost','failed_cost'):
        print(k,sum(bool(x[k]) if k=='pair' else x[k] for x in r))
    for k in ('random_cost','failed_cost'):
        print('within cap',k,sum(x['exact'] and x[k]<=x['cap'] for x in r))
    for arm in ('baseline','full','random','failed'):
        a=[s['arms'][arm] for s in data]
        print(arm,'exact, withheld %, development %, coverage %, outside %')
        print(np.mean([[x['exact'],x['heldout']/32.4,x['dev']['hits']/255.68,x['dev']['covered']/15.98,x['outside']['hits']/40.96] for x in a],0))
        print([x['exact'] for x in a])
    print('near wrong hidden',sum(x['near_wrong'] and not x['change_visible'] for x in r))
if __name__=='__main__':report(json.loads(Path(__file__).with_name('relation.json').read_text()))
