"""Independent float64 forcing draws and a dealiased CPU flux replay from the initial field."""
import argparse
import hashlib
from pathlib import Path
import time
import numpy as np

if __package__:
    from . import risk_reveal as study
else:
    import risk_reveal as study

a,fx,need=study.a,study.a.phase.fx,study.need
LABELS=("fresh","t60","t70","t80","t90","S","SA","SP","SAX","SAY")
GRIDS=("low","time","full")
GROUPS=tuple(range(0,2048,32))
SPECS={"low":(64,21,10),"time":(64,21,20),"full":(128,42,20)}


def inputs(i,known):
    need(i in GROUPS and known.shape==(3,),"assignment or heading")
    all_paths={}
    drives=[]
    for num,label in enumerate(LABELS):
        stream=np.random.PCG64(5592190509694652416+16*i+num)
        def draw():
            return int(stream.random_raw())//16
        def duration(low):
            m=15-low
            need(1<=m<=6,"wrong duration")
            while True:
                u=int(stream.random_raw())
                if u<2**64-(2**64)%m:
                    return low+u%m
        if num<5:
            t0=50+10*num
            events=[s for s in all_paths.get("fresh",[]) if s[0]<=t0]
            time0=events[-1][0] if events else 50
            age=t0-time0+1
            t=time0+duration(max(age,9))
            while t<=100:
                events.append((t,draw(),draw(),draw()))
                t+=duration(9)
        else:
            events=[]
            for t,y,x,amp in all_paths["fresh"]:
                yy=y if label in ("SP","SAY") else draw()
                xx=x if label in ("SP","SAX") else draw()
                b=amp if label in ("SA","SAX","SAY") else draw()
                events.append((t,yy,xx,b))
        all_paths[label]=events
        # No information after period 50 is read from the original history.
        f=np.tile(known.astype(float),(51,1))
        for t,y,x,b in events:
            change=(.6+.8*((np.array([y,x],dtype=float)+.5)/2**60))*np.pi
            f[t-50:,:2]=(f[t-51,:2]+change)%(2*np.pi)
            f[t-50:,2]=.8+.5*((b+.5)/2**60)
        drives.append(f)
    need(all_paths==study.schedules(i),"independent event draw")
    data=np.stack(drives)
    need(data.shape==(10,51,3) and (data[:,:9]==known).all(),"observed history")
    return data,study.fingerprint(all_paths)


def solver(case,i,key,progress=False):
    grid,cut,n=SPECS[key]
    start=time.monotonic()
    q=case["before"]
    drives,finger=inputs(i,q[-1])
    op=fx.flow.Flux(grid,cut,100.,.05/n)
    maps=fx.flow.unpack(case["jets"],grid,cut)
    z=fx.flow.unpack(case["initial"],grid,cut)
    coeff=fx.coefficients(q)
    reach=[]
    for t,cmd in enumerate(case["control"]):
        force=fx.flow.forcing(coeff[t],grid)+fx.control(cmd,maps)
        z=fx.solve(op,z,force[None],n)
        reach.append(float(.5*op.inner(z,z)[0]))
    u=case["action"]
    act=fx.control(u,maps)
    f=fx.flow.forcing(coeff[-1],grid)
    y=fx.solve(op,np.repeat(z,2,axis=0),np.stack((f,f+act)),n)
    y=y[:,None]
    slot=np.zeros(10,dtype=np.int64)
    output=[fx.energy(op,y)[slot]]
    sizes=[1]
    # Cache exact common prefixes. A shared current phase alone does not permit merging.
    for h in range(1,51):
        indices={}
        cols=[]
        for j,row in enumerate(drives):
            signature=(int(slot[j]),row[h].tobytes())
            if signature not in indices:
                indices[signature]=len(indices)
                cols.append(j)
        ids=np.array([indices[int(slot[j]),row[h].tobytes()] for j,row in enumerate(drives)])
        force=np.stack([fx.flow.forcing(w,grid) for w in fx.coefficients(drives[cols,h])])
        y=y[:,slot[cols]]
        count=len(cols)
        y=fx.solve(op,y.reshape(2*count,grid,-1),np.tile(force,(2,1,1)),n).reshape(2,count,grid,-1)
        slot=ids
        output.append(fx.energy(op,y)[slot])
        sizes.append(count)
        if progress and h%10==0:
            print("flux",i,key,"paid",50+h,"seconds",round(time.monotonic()-start,3),flush=True)
    result=dict(history=np.array(reach),trace=np.stack(output),fee=np.array(.01*np.mean(u**2)),
                counts=np.array(sizes,dtype=np.int64),drivers=drives)
    audit(result)
    return result,dict(inputs=finger,traces=10,steps=n*(49+2*sum(sizes)),count=sum(sizes),
                       substeps=n,cutoff=cut,grid=grid)


def audit(x):
    need(x["trace"].shape==(51,10,4) and x["drivers"].shape==(10,51,3) and
         x["counts"].shape==(51,) and x["history"].shape==(49,),"solver shape")
    need(0.<=x["fee"]<.000901 and np.isfinite(x["drivers"]).all(),"charge and inputs")
    trace=x["trace"]
    zero,paid,aligned,square=trace.transpose(2,0,1)
    finite=np.isfinite(trace).all(2)
    need((zero[finite]>=0).all() and (paid[finite]>=0).all() and (square[finite]>=0).all(),"negative norm")
    np.testing.assert_allclose((paid-zero)[finite],(aligned+square)[finite],rtol=2.e-11,atol=2.e-11)
    for h in range(51):
        seen={}
        for j,path in enumerate(x["drivers"]):
            key=path[:h+1].tobytes()
            if key in seen:
                np.testing.assert_array_equal(trace[h,seen[key]],trace[h,j])
            else:
                seen[key]=j
        need(len(seen)==x["counts"][h],"incorrect number of integrations")
    return (paid-zero).cumsum(0)+x["fee"],np.logical_and.accumulate(finite,axis=0)


def roster(name,parent=None):
    need(parent is None and name in ("pilot","resolve"),"unregistered")
    return [dict(env="jets",scheme=k,group=i,source=a.SOURCE,stage=name,role="reveal_grid_development",
                 precision="float64 phases and complex128 flux",backend="cpu",start=63,labels=list(LABELS),
                 first=50,horizon=100,root_seed=5592190509694652416+16*i)
            for k in reversed(GRIDS) for i in GROUPS if (i==0)==(name=="pilot")]


def execute(c,target):
    import torch
    from pde_wm.wave10.common import hashes
    path=Path("outputs/wave10_risk/reduced/flux_demo168/jets.npz")
    q=a.phase.read(path,"jets")
    result,info=solver(q,c["group"],c["scheme"],True)
    data={k:torch.from_numpy(value) for k,value in result.items()}
    files={Path(name).name:hashlib.sha256(Path(name).read_bytes()).hexdigest()
           for name in (__file__,fx.__file__,fx.flow.__file__)}
    return data,dict(config=c,results=hashes(data),source_code=files,**info)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("--scheme",choices=GRIDS,default="low")
    p.add_argument("--group",type=int,default=0)
    x=p.parse_args()
    result,meta=solver(a.phase.read(x.input,"jets"),x.group,x.scheme,True)
    print(meta,audit(result)[0][-1])
