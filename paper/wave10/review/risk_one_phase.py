"""One localized forcing intervention on two historical prefixes. NumPy/SciPy replay or CPU job interface."""
from pathlib import Path
import argparse
import hashlib
import numpy as np

if __package__:
    from . import risk_future_flux as fx
else:
    import risk_future_flux as fx

HASH={"turb":"9726498a4660b1a55a6df0e2efb3c7bd7cff29e685b68f918b206fbd019e685a",
      "jets":"e5e151fdf9b1664ab1b30acb0ff86aaa0c8acdc22206684773841373b8cb51b6"}
SCHEMES=("low","fine","full","ultra","ultra_full")
SEGMENTS={"turb":(57,68,77,88,97),"jets":(60,70,82,91)}
SAMPLE=(np.arange(5)+.5)/5
PDE_ROOT=Path("outputs/wave10_risk/reduced/flux_demo168")
need=fx.flow.need


def read(path,env):
    need(fx.flow.digest(path)==HASH[env],"changed history")
    with np.load(path,allow_pickle=False) as source:
        item=dict(source)
    fx.input_checks(item)
    return item


def angles(fp):
    """Supported rotations on both axes in units of pi. Index of a jump is the first changed row."""
    need(fp.shape==(100,3) and np.isfinite(fp).all(),"input clock")
    cuts=np.flatnonzero(np.diff(fp[:,0]))+1
    need(7<=cuts[0]<=12 and 100-cuts[-1]<=14 and np.all((np.diff(cuts)>=9)&(np.diff(cuts)<=14)),
         "impossible switching times")
    np.testing.assert_array_equal(cuts,np.flatnonzero(np.diff(fp[:,1]))+1)
    need(set(np.flatnonzero(np.diff(fp[:,2]))+1)<=set(cuts),"amplitude changed outside switch")
    phase=fp[:,:2].astype(float)
    d=(phase[cuts]-phase[cuts-1])/np.pi%2.
    need((d>.6-2.e-6).all() and (d<1.4+2.e-6).all(),"illegal turn")
    return cuts,d


def interval(d,j,axis):
    need(0<=j<len(d) and axis in (0,1),"invalid turn")
    if j+1<len(d):
        total=d[j,axis]+d[j+1,axis]
        lower,upper=max(.6,total-1.4),min(1.4,total-.6)
    else:
        lower,upper=.6,1.4
    need(lower<upper and lower-2.e-6<=d[j,axis]<=upper+2.e-6,"null or inconsistent angular range")
    return lower,upper


def change(case,start,axis):
    original=np.concatenate((case["before"],case["after"][0]))
    cuts,d=angles(original)
    need(start>=50 and start in cuts,"cannot change the prefix")
    j=int(np.flatnonzero(cuts==start)[0])
    stop=int(cuts[j+1]) if j+1<len(cuts) else 100
    lower,upper=interval(d,j,axis)
    values=lower+(upper-lower)*SAMPLE
    phi=(float(original[start-1,axis])+np.pi*values)%(2*np.pi)
    copies=np.repeat(original[None],len(values),axis=0)
    copies[:,start:stop,axis]=phi[:,None].astype(np.float32)
    u=fx.coefficients(original)
    for i,q in enumerate(copies):
        at,now=angles(q)
        np.testing.assert_array_equal(cuts,at)
        np.testing.assert_allclose(now[j,axis],values[i],atol=2.e-6,rtol=0.)
        if j+1<len(d):
            np.testing.assert_allclose(np.sum(now[j:j+2,axis]),d[j:j+2,axis].sum(),atol=2.e-6,rtol=0.)
        np.testing.assert_array_equal(q[:start],original[:start])
        np.testing.assert_array_equal(q[stop:],original[stop:])
        np.testing.assert_array_equal(q[:,[1-axis,2]],original[:,[1-axis,2]])
        np.testing.assert_allclose((u**2).reshape(100,2,2).sum(2),
                                   (fx.coefficients(q)**2).reshape(100,2,2).sum(2),atol=2.e-14,rtol=1.e-13)
    return dict(case,after=copies[:,50:].copy()),dict(lower=float(lower),upper=float(upper),origin=float(d[j,axis]),
             values=values.tolist(),turn=int(start),end=stop,axis=("y","x")[axis])


def roster(name,parent=None):
    need(parent is None and name in ("sweep","resolve"),"unassigned roster")
    grids=("low",) if name=="sweep" else ("ultra_full","ultra","full","fine")
    return [dict(env=e,scheme=scheme,turn=t,axis=axis,source=HASH[e],stage="segment",role="phase_development",
                 backend="cpu",precision="complex128 flux, phase cast float32",start=63,n=5,horizon=100)
            for scheme in grids for e in ("turb","jets") for t in SEGMENTS[e] for axis in (0,1)]


def solve(case,c,progress=False):
    env=c["env"]
    need(c["source"]==HASH[env] and c["turn"] in SEGMENTS[env] and c["scheme"] in SCHEMES,"unregistered")
    original=np.concatenate((case["before"],case["after"][0]))
    cuts,_=angles(original)
    need(tuple(int(t) for t in cuts if t>=50)==SEGMENTS[env],"segment assignment")
    x,design=change(case,c["turn"],c["axis"])
    r=fx.trial(x,env,c["scheme"],progress)
    d,ok=fx.audit(r)
    idx=c["turn"]-49
    np.testing.assert_allclose(d[:idx],np.repeat(d[:idx,:1],5,axis=1),atol=2.e-11,rtol=1.e-10,equal_nan=True)
    r.update(delta=d,valid=ok)
    return r,dict(design=design,invalid=int((~ok[-1]).sum()),
                  sequence=hashlib.sha256(x["after"].tobytes()).hexdigest(),steps=int(r["steps"]))


def execute(c,target):
    import torch
    from pde_wm.wave10.common import hashes
    case=read(PDE_ROOT/(c["env"]+".npz"),c["env"])
    r,info=solve(case,c,True)
    payload={k:torch.from_numpy(x) for k,x in r.items()}
    return payload,dict(info,config=c,output_ids=hashes(payload),source=fx.flow.digest(Path(__file__)),
                        solver=fx.flow.digest(Path(fx.flow.__file__)))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input",type=Path)
    ap.add_argument("env",choices=HASH)
    ap.add_argument("turn",type=int)
    ap.add_argument("axis",choices=("y","x"))
    ap.add_argument("--scheme",choices=SCHEMES,default="low")
    args=ap.parse_args()
    c=dict(env=args.env,turn=args.turn,axis=int(args.axis=="x"),scheme=args.scheme,source=HASH[args.env])
    result,meta=solve(read(args.input,args.env),c,True)
    print(meta["design"])
    print("D100",result["delta"][-1])
