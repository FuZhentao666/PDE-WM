"""Independent advective-form CPU check of Turb terminal decisions with optional integer replay."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import os
import time
import numpy as np
from scipy import fft
if __package__:
    from . import risk_last_review as audit, risk_impulse as flux
else:
    import risk_last_review as audit, risk_impulse as flux

need,core,rt=audit.need,audit.core,audit.rt
SPECS=dict(low=(64,21,40),time=(64,21,80),full=(128,42,80))


class Advective:
    def __init__(self,spec):
        n,k,l=spec
        need(n>3*k and l>=40,"grid")
        self.n,self.l=n,l
        self.h=.1/l
        y=fft.fftfreq(n,1/n)[:,None]
        x=fft.rfftfreq(n,1/n)[None]
        p=x*x+y*y
        self.mask=(x<=k)&(abs(y)<=k)&(p>0)
        self.damping=-.001*p
        self.mult=1j*np.stack(np.broadcast_arrays(y/np.maximum(1,p),-x/np.maximum(1,p),x,y))
        self.size=np.where(x==0,.5,1.)

    def rotate(self,w,f):
        u,v,dx,dy=fft.irfft2(w[:,None]*self.mult[None],norm="forward",workers=1).swapaxes(0,1)
        adv=fft.rfft2(u*dx+v*dy,norm="forward",workers=1)
        return f+self.damping*w-adv*self.mask

    def step(self,w,f):
        h=self.h
        a=self.rotate(w,f)
        b=self.rotate(w+h*a*.5,f)
        c=self.rotate(w+h*b*.5,f)
        d=self.rotate(w+h*c,f)
        return w+(a+d+2*(b+c))*(h/6.)

    def period(self,w,f):
        for _ in range(self.l):
            w=self.step(w,f)
        return w,((np.abs(w)**2)*self.size).sum(axis=(-2,-1))


def turn(v,row):
    if not row:
        return v
    u=v.reshape(2,2)
    k=np.array(row[:2])/100.
    dot=(k*k-1)/(k*k+1)
    sine=2*k/(k*k+1)
    p=u/np.linalg.norm(u,axis=1)[:,None]
    result=dot[:,None]*p+sine[:,None]*np.stack([-p[:,1],p[:,0]],axis=1)
    return (result*row[-1]*.001).ravel()


def branch(field,jets,action,current,periods,events,spec):
    n,k,l=spec
    op=Advective(spec)
    start=flux.unpack(field[None],n,k)
    trial=np.sum(action[:,None,None]*flux.unpack(jets,n,k),axis=0)
    known=flux.forcing(current,n)
    w=np.repeat(start,2,0)
    first=np.stack([known,known+trial])
    delta=.01*(action@action)/8
    labels=[]
    for i in range(periods):
        w,values=op.period(w,first if i==0 else known)
        delta+=values[1]-values[0]
        labels.append(delta)
    end=np.stack([flux.forcing(v,n) for v in events])
    _,charges=op.period(np.repeat(w,len(events),axis=0),np.tile(end,(2,1,1)))
    return np.asarray(labels),delta+charges[len(events):]-charges[:len(events)]


def build(data):
    out=[]
    for (fit,j),(h,y,states,proofs) in sorted(data.items()):
        for index,(field,a) in enumerate(zip(states,proofs)):
            t=a["t"]
            i=t-493
            col=a["arms"][0]
            out.append((dict(fit=fit,start=j,id=index,t=t,local_path=0 in a["arms"],guard_path=3 in a["arms"]),
                        field[0]+1j*field[1],h["jets"],y["action"][i,col],y["future"][i],y["future"][-1],a,
                        float(y["actual"][i,col]),float(y["hold"][i,col]),int(y["age"][i,0])))
    return out


def run(data,ints=False):
    tag,field,jets,cmd,v,end,a,D,held,age=data
    tic=time.perf_counter()
    traces={"actual":end,"hold":v}
    for m,w in enumerate(a["witness"]):
        traces[f"w{m}"]=turn(v,w["trial"])
    coords=list(dict.fromkeys(tuple(z.tolist()) for z in traces.values()))
    length=500-tag["t"]
    indexes={k:coords.index(tuple(x.tolist())) for k,x in traces.items()}
    values={}
    for name,spec in SPECS.items():
        labels,changes=branch(field,jets,cmd,v,length,coords,spec)
        values[name]=(labels,changes)
    if ints:
        start=flux.unpack(field[None],64,21)[0]
        result=core.inspect(start,core.a.field(jets),cmd,v,length,age+length<=14)
        stored={k:q for k,q in a.items() if k not in ("t","arms")}
        need(audit.trimmed(result)==audit.trimmed(stored),"integer recurrence mismatch")
    rows=[]
    for name,slot in indexes.items():
        value={k:q[1][slot] for k,q in values.items()}
        primary=value["low"]
        budget=a["interval"]
        reference={"actual":D,"hold":held}.get(name)
        if name.startswith("w"):
            x=a["witness"][int(name[1:])]
            budget=None if "failed" in x else [x["lower"],x["upper"]]
        allowed=name!="hold" or age+length<=14
        if not allowed:
            budget=None
        signs={g:int(np.sign(v)) if np.isfinite(v) else None for g,v in value.items()}
        invalid=not all(np.isfinite(y) for y in value.values())
        missed=None if not budget else not (budget[0]/core.Z-1.e-9<=primary<=budget[1]/core.Z+1.e-9)
        rows.append(dict(tag,trace=name,eligible=allowed,unique=slot,replay=reference,**value,
                         finite=not invalid,nominal_miss=missed,disc=None if reference is None else abs(primary-reference),
                         flip_time=None if invalid else signs["low"]!=signs["time"],
                         flip_full=None if invalid else signs["low"]!=signs["full"],
                         sign=audit.signed(a["interval"])))
    return rows,dict(tag,pid=os.getpid(),seconds=time.perf_counter()-tic,unique=len(coords),integers=ints,
                     pairs=sum(n for _,_,n in SPECS.values())*(length+len(coords)))


def review(root,out,pilot=False,workers=1,ints=False,limit=None):
    bank,_=audit.inventory(root,pilot)
    calls=build(bank)
    need(1<=workers<=36 and calls,"workers or assignment")
    if limit is not None:
        need(1<=limit<=len(calls),"limit")
        calls=calls[:limit]
    data={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        queue={pool.submit(run,c,ints):i for i,c in enumerate(calls)}
        for f in as_completed(queue):
            i=queue[f]
            data[i]=f.result()
            print("checked",i,data[i][1],flush=True)
    rows=[x for i in range(len(calls)) for x in data[i][0]]
    work=[data[i][1] for i in range(len(calls))]
    stem=("last_pilot" if pilot else "last")+("_part" if limit else "")
    rt.write_table(out/(stem+"_grid.csv"),rows)
    rt.write_table(out/(stem+"_grid_work.csv"),work)
    need(not any(x["nominal_miss"] or (x["disc"] or 0)>1.e-8 for x in rows),"nominal grid inconsistency")
    print("events",len(work),"rows",len(rows),"invalid",sum(not x["finite"] for x in rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--integers",action="store_true")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--limit",type=int)
    args=p.parse_args()
    review(args.root,args.out,args.pilot,args.workers,args.integers,args.limit)
