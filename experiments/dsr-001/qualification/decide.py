"""Apply locked qualification without selecting checkpoints."""
from pathlib import Path
import hashlib
import json

def decide(result, controls):
    assert result['source']==hashlib.sha256(Path('sequence.py').read_bytes()).hexdigest()
    assert result['steps']==1500 and result['seed']==271828
    assert result['train']['total']==81*16 and result['development']['total']==1598*16
    base=max(controls['copy'],controls['accuracy'][0][0],controls['accuracy'][0][2])
    def rate(group,key='correct'):
        row=result[group]
        assert 0<=row[key]<=row['total']
        return row[key]/row['total']
    t=rate('train')
    d=rate('development')
    m=rate('development','mispaired')
    checks={'training':t>=.8,'development':d>base,'pairing':d-m>=.10}
    return dict(training=t,development=d,mispaired=m,drop=d-m,control=base,
                checks=checks,qualified=all(checks.values()))
if __name__=='__main__':
    print(json.dumps(decide(json.loads(Path('sequence.json').read_text()),
                            json.loads(Path('qualification.json').read_text())),indent=2))
