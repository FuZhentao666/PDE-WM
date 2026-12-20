"""Open-loop audit of one fixed pulse at t=50, using an independent Fourier flux formulation."""
import argparse
from pathlib import Path
import time
import numpy as np

if __package__:
    from . import risk_impulse as flow
else:
    import risk_impulse as flow

CUT=50
SPECS={"low":(64,21,1),"time":(64,21,2),"wide":(128,42,1),
       "fine":(128,42,2),"full":(128,42,2),"ultra":(256,85,4),"ultra_full":(256,85,4)}
ENV={"turb":(1000.,.1,40),"jets":(100.,.05,10)}
ENDS=(50,60,80,100,200,500)


def setup(env,scheme,jets):
    re,period,sub=ENV[env]
    n,k,scale=SPECS[scheme]
    count=sub*scale
    return flow.Flux(n,k,re,period/count),count,flow.unpack(jets,n,k)


def input_checks(x):
    history=x["control"]
    act=x["action"]
    grid=x["initial"]
    prefix=x["before"]
    after=x["after"]
    flow.need(history.shape==(49,8) and act.shape==(8,) and grid.shape==(1,43,22)
              and x["jets"].shape==(8,43,22),"wrong origin or command")
    flow.need(prefix.shape==(CUT,3) and after.ndim==3 and len(after)==5 and
              after.shape[2]==3 and after.shape[1] in (50,450),"wrong phase clock")
    flow.need(all(a.dtype==np.float64 for a in (act,history)) and
              all(a.dtype==np.float32 for a in (prefix,after)),"source rounding")
    flow.need(np.all(abs(history)<=.300001) and np.all(abs(act)<=.300001),"action box")
    flow.need(all(np.isfinite(a).all() for a in (history,act,grid,x["jets"],prefix,after)),"nonfinite input")


def coefficients(fp):
    y,x,a=np.moveaxis(fp.astype(float),-1,0)
    return np.stack([a*np.cos(y),a*np.sin(y),a*np.cos(x),a*np.sin(x)],axis=-1)


def control(u,jets):
    return np.sum(u[:,None,None]*jets,axis=0)


def solve(op,state,force,count):
    with np.errstate(over="ignore",invalid="ignore",under="ignore"):
        for _ in range(count):
            state=op.step(state,force)
    return state


def reached(q,env,scheme):
    phase=coefficients(q["before"])
    native=scheme if scheme in ("full","ultra_full") else "low"
    a,m,maps=setup(env,native,q["jets"])
    z=flow.unpack(q["initial"],a.n,SPECS[native][1])
    for t,u in enumerate(q["control"]):
        z=solve(a,z,flow.forcing(phase[t],a.n)[None]+control(u,maps)[None],m)
    if SPECS[scheme][0]!=a.n:
        box=np.concatenate((z[:,:22,:22],z[:,-21:,:22]),axis=1)
        if np.isfinite(box).all():
            z=flow.unpack(box,*SPECS[scheme][:2])
        else:
            n=SPECS[scheme][0]
            z=np.full((1,n,n//2+1),np.nan+0j)
    return z,phase[-1]


def energy(a,w):
    z,paid=w
    d=paid-z
    base=a.inner(z,z)*.5
    pulse=a.inner(paid,paid)*.5
    return np.stack((base,pulse,a.inner(z,d),a.inner(d,d)*.5),axis=-1)


def trial(q,env,scheme,progress=False):
    """Independent variables only. No stored energy or post-trajectory state is read."""
    input_checks(q)
    start=time.monotonic()
    op,n,maps=setup(env,scheme,q["jets"])
    z,current=reached(q,env,scheme)
    future=coefficients(q["after"])
    k=len(future)
    direct=flow.forcing(current,op.n)
    force=np.stack((direct,direct+control(q["action"],maps)))
    w=solve(op,np.repeat(z,2,axis=0),force,n)
    log=[np.tile(energy(op,w),(k,1))]
    w=np.repeat(w[:,None],k,axis=1)
    for j,f in enumerate(future.transpose(1,0,2)):
        field=np.stack([flow.forcing(c,op.n) for c in f])
        w=solve(op,w.reshape(2*k,op.n,-1),np.tile(field,(2,1,1)),n).reshape(2,k,op.n,-1)
        log.append(energy(op,w))
        if progress and (j==0 or (j+1)%10==0):
            print("flux",scheme,j+1,len(future[0]),round(time.monotonic()-start,2),flush=True)
    fee=.01*np.square(q["action"]).mean()
    energy_log=np.stack(log)
    h=CUT+future.shape[1]
    degrees=49*(n if scheme in ("full","ultra_full") else ENV[env][2])+(2+2*k*(h-CUT))*n
    return dict(trace=energy_log,fee=np.array(fee),steps=np.array(degrees),origin_energy=.5*op.inner(z,z))


def audit(r):
    log=r["trace"]
    flow.need(log.shape in ((51,5,4),(451,5,4)) and r["fee"].shape==() and
              0.<=r["fee"]<=.000901,"bad replay")
    np.testing.assert_allclose(log[0],np.tile(log[0,0],(5,1)),atol=0.,rtol=0.,equal_nan=True)
    zero,paid,a,q=np.moveaxis(log,-1,0)
    ok=np.isfinite(log).all(2)
    flow.need((q[ok]>=0.).all() and (zero[ok]>=0.).all() and (paid[ok]>=0.).all(),"negative energy")
    scale=np.maximum(1.,np.maximum(zero[ok],paid[ok]))
    np.testing.assert_allclose(((paid-zero)-(a+q))[ok]/scale,0.,atol=3.e-12)
    return (paid-zero).cumsum(0)+r["fee"],np.logical_and.accumulate(ok,axis=0)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input",type=Path)
    ap.add_argument("--env",choices=ENV,required=True)
    ap.add_argument("--scheme",choices=SPECS,default="low")
    args=ap.parse_args()
    with np.load(args.input,allow_pickle=False) as z:
        q=dict(z)
    r=trial(q,args.env,args.scheme,True)
    d,valid=audit(r)
    for t in ENDS:
        if t-CUT<len(d):
            print(t,np.where(valid[t-CUT],d[t-CUT],np.nan),flush=True)


if __name__=="__main__":
    main()
