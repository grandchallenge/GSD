"""Ordinary training only. One engineering seed, two fixed endpoints. No terminal evaluation."""
import time, json, hashlib
from pathlib import Path
import torch
from torch import nn
import numpy as np
from qualify import split, universe, STATES

def main():
    torch.set_num_threads(1)
    torch.manual_seed(271828)
    torch.cuda.set_per_process_memory_fraction(.18)
    device='cuda'
    train,dev,_=universe()
    bank=torch.tensor(np.stack([t for p,t in train.values()]),device=device)
    states=torch.tensor(STATES,device=device)
    class Learner(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed=nn.Linear(24,256)
            self.layers=nn.ModuleList([nn.TransformerEncoderLayer(256,8,1024,0.,'gelu',batch_first=True,norm_first=True) for _ in range(7)])
            self.out=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,12))
        def forward(self,x,y,q):
            rows=torch.cat([x,y],-1)
            query=torch.cat([q,torch.zeros_like(q)],-1)
            z=self.embed(torch.cat([rows,query[:,None]],1))
            for layer in self.layers:z=layer(z)
            return self.out(z[:,-1]).reshape(-1,3,4)
    eye=torch.eye(4,device=device)[states].flatten(1)
    net=Learner().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0003)
    scaler=torch.amp.GradScaler('cuda')
    start=time.monotonic()
    for i in range(3000):
        t=bank[torch.randint(81,(128,),device=device)]
        ix=torch.rand(128,64,device=device).argsort(1)[:,:5]
        labels=t.gather(1,ix)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            logits=net(eye[ix[:,:4]],eye[labels[:,:4]],eye[ix[:,4]])
            loss=nn.functional.cross_entropy(logits.flatten(0,1),states[labels[:,4]].flatten())
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if (i+1)%250==0:print(i+1,float(loss.detach()),flush=True)
        if i+1 not in (1500,3000):continue
        net.eval()
        result={}
        raw=[]
        with torch.no_grad():
            for label,pool in [('train',train),('development',dev)]:
                counts=[0,0]; total=0
                for j in range(0,len(pool),16):
                    tasks=sorted(pool.items())[j:j+16]
                    ix=np.stack([np.r_[a[:4],b] for a,b in (split(41000+k) for k in range(j,j+len(tasks)))])
                    iy=np.stack([t[row] for row,(_,(_,t)) in zip(ix,tasks)])
                    x,y=[torch.tensor(a,device=device) for a in (ix,iy)]
                    for k,s in enumerate([y[:,:4],y[:,:4].roll(1,1)]):
                        logits=net(eye[x[:,:4]].repeat_interleave(16,0),eye[s].repeat_interleave(16,0),eye[x[:,4:].flatten()])
                        counts[k]+=int((logits.argmax(-1)==states[y[:,4:].flatten()]).all(1).sum())
                        if label=='development' and k==0:raw.append(logits.cpu().numpy())
                    total+=len(tasks)*16
                result[label]=dict(correct=counts[0],mispaired=counts[1],total=total)
        result.update(parameters=sum(p.numel() for p in net.parameters()),seconds=time.monotonic()-start,
                      peak_reserved=torch.cuda.max_memory_reserved(),torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
                      seed=271828,steps=i+1,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        path=Path.home()/'dsr-gap-01'/str(i+1)
        torch.save(dict(net=net.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),batch=i+1),path.with_suffix('.pt'))
        result['updates']=int(next(iter(opt.state.values()))['step'])
        result['checkpoint']=hashlib.sha256(path.with_suffix('.pt').read_bytes()).hexdigest()
        np.save(path.with_suffix('.npy'),np.concatenate(raw))
        path.with_suffix('.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
        net.train()
if __name__=='__main__':main()
