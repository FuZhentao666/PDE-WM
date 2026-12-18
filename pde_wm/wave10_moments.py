"""Measure the role of the sensor second moment, prediction target and effort.

The nominal estimator receives sensor increments, actions, valid-prefix flags,
known noise and simulator specifications, but no realized load labels. All
training windows come from the fixed development teacher, which uses privileged
state feedback. The supervised reference uses the same streams and real loads.
"""
from __future__ import annotations

import math
import time

import torch

from . import wave10_phase as ph
from .wave10.common import hashes,ident,load,tensor_id,atomic
from .wave10.forcing import feedback,coefficients
from .wave10.load_filter import RIDGE,TAPS,_noise,restore_observer
from .wave10.physical import _device
from .wave10_decoder import conservative_signal,prior,radius


def training_input(env):
    """Read only sensor-side calibration variables after checking teacher hashes."""
    from .wave10.teaching import file_for
    from .wave10.harmonics import attached
    rows=[]
    ids=[]
    for shard in range(8):
        data=load(file_for(env,42,shard))
        f,meta=data["fields"],data["meta"]
        key=meta["stream_id"]
        if (meta["split"]!="train_100" or meta["env"]!=env or meta["ds"]!=42
                or key!=ident(hashes(f)) or (meta["n"],meta["horizon"])!=(256,192)):
            raise ValueError("Incorrect fixed calibration stream")
        y=attached(env,42,shard,"cosine_grid",key)
        ids.append(key)
        rows.append((y,f["action"],f["valid"]))
    y,a,valid=[torch.cat(v) for v in zip(*rows)]
    valid[:,-1]=False
    return y,a,valid,ident(ids)


def covariance(y,action,valid,response):
    """No force labels, phase samples or full-state arrays enter this estimator."""
    n,t,m=y.shape
    if (action.shape!=(n,t-1,8) or valid.shape!=(n,t) or valid.dtype!=torch.bool
            or valid[:,-1].any() or (~valid[:,:-1]&valid[:,1:]).any()):
        raise ValueError("Misaligned calibration paths")
    count=int(valid[:,TAPS:].sum())
    if count<1:
        raise ValueError("No training windows")
    size=TAPS*m
    out=torch.zeros(size,size,dtype=torch.double)
    for lo in range(0,n,32):
        g=slice(lo,lo+32)
        d=y[g].double().diff(dim=1)-action[g].double()@response.double()
        window=d.unfold(1,TAPS,1)[valid[g,TAPS:]].reshape(-1,size)
        if not torch.isfinite(window).all():
            raise ValueError("Nonfinite window in accepted training data")
        out.addmm_(window.T,window)
    return out/count,count


def nominal_filters(xx,z,native,sigma):
    # xx is the clean sensor moment. Model sensor noise analytically.
    signal,cross=prior(z.double(),native.double(),TAPS)
    actual=xx+_noise(len(z),sigma)
    ridge=RIDGE*max(float(actual.diagonal().mean()),1.e-12)
    A=actual+ridge*torch.eye(len(actual),dtype=torch.float64)
    projected=conservative_signal(xx,signal)
    adjusted=A+projected-xx
    iso=torch.eye(len(xx),dtype=torch.double)*float((projected-signal).diagonal().mean())
    unit=torch.linalg.solve(A+signal+iso-xx,cross)
    diag=torch.diag(torch.diagonal(projected-signal))
    weights=dict(nominal=torch.linalg.solve(adjusted,cross),unadjusted=torch.linalg.solve(A,cross),
                 diagonal=torch.linalg.solve(A+signal+diag-xx,cross),isotropic=unit)
    return weights,actual,dict(ridge=ridge,correction=float((adjusted-A).norm()/A.norm()),
                              removed_negative_modes=int((torch.linalg.eigvalsh(xx-signal)<0).sum()),
                              smallest_residual=float(torch.linalg.eigvalsh(xx-signal).min()),
                              condition=float(torch.linalg.cond(adjusted)))


def build(env):
    """Calibration at a single development dataset, independent of test inputs."""
    pde,ops,ref=ph.operators(env,0)
    meta=ph.metadata(env)
    z,_=ph.harmonic_decoder(pde,meta)
    r=ops["arrays"][0]["response"]
    y,a,valid,stream=training_input(env)
    xx,count=covariance(y,a,valid,r)
    matrix,S,info=nominal_filters(xx,z,ops["native"],meta["noise_std"])
    # Only after all nominal, diagonal, isotropic and unadjusted matrices are
    # finalized may the realized-label checkpoint enter this comparison.
    trained,src=restore_observer(env,42,42,"load_filter","forcing","cosine_grid","cpu")
    if (src["state_id"]!=ph.FROZEN_IDS[env] or not torch.equal(r,trained.response)
            or src["stream_id"]!=stream):
        raise ValueError("Misaligned calibration source")
    matrix["supervised"]=trained.weight.double()@trained.directions.double()
    norm={k:float(torch.trace(v.T@S@v).sqrt()) for k,v in matrix.items()}
    if not all(math.isfinite(v) and v>0 for v in norm.values()):
        raise ValueError("Degenerate expected effort")
    ratio=norm["supervised"]/norm["nominal"]
    matrix["match_nominal"]=ratio*matrix["nominal"]
    matrix["match_supervised"]=matrix["supervised"]/ratio
    for k in ("nominal","supervised"):
        for label,scale in (("half",.5),("threehalf",1.5),("double",2.)):
            matrix[f"{label}_{k}"]=scale*matrix[k]
    w={k:v.float().contiguous() for k,v in matrix.items()}
    report=dict(**info,stream=stream,windows=count,training_data=42,frozen_id=src["state_id"],
                moments=tensor_id(xx),weights=hashes(w),expected_norm=norm,ratio=ratio,
                inputs=hashes(dict(clean=y,executed=a,valid=valid)),sigma=meta["noise_std"],
                radii={k:radius(r,v) for k,v in w.items()})
    report["id"]=ident(report)
    return w,report


def cases(full):
    core=["zero","nominal","supervised","match_nominal","match_supervised","diagonal","isotropic",
          "unadjusted","yoke_nominal","yoke_supervised","threehalf_supervised"]
    if full:
        core+=["half_supervised","double_supervised","half_nominal","threehalf_nominal","double_nominal",
               "dir_nominal","dir_supervised"]
    return core


def direction(a,b):
    """Unit direction of a at the smaller of norm(b) and its own box limit."""
    v=a/a.norm(dim=1,keepdim=True).clamp_min(1.e-14)
    bound=1.2/v.abs().amax(1,keepdim=True).clamp_min(1.e-14)
    return v*torch.minimum(b.norm(dim=1,keepdim=True),bound)


def yoke(a,b):
    # Two distinct trajectories share only a scalar intervention. This is an
    # explicitly nondeployable comparison, with common actual cost of effort.
    r=torch.minimum(a.norm(dim=1,keepdim=True),b.norm(dim=1,keepdim=True))
    def rescale(x):
        norm=x.norm(dim=1,keepdim=True)
        return x*torch.where(norm>0,r/norm,torch.zeros_like(norm))
    return rescale(a),rescale(b)


class Memory:
    """All methods see the same six increments, zero-padded at startup."""
    def __init__(self,ops,weights,tag):
        self.last=None
        self.frames=None
        self.tag=tag
        self.w=weights
        self.ops=ops
        self.response=ops["arrays"][0]["response"]

    def command(self,t,y,action):
        if t==0:
            self.last=y
            self.frames=y.new_zeros(*y.shape,TAPS)
            return torch.zeros_like(action),torch.zeros_like(action)
        d=y-self.last-action@self.response
        self.last=y
        self.frames=torch.cat((self.frames[:,:,1:],d[:,:,None]),dim=2)
        v=self.frames.flatten(1)
        key=self.tag.removeprefix("yoke_").removeprefix("dir_")
        q=v@self.w[key]
        a=-feedback(q,"forcing_span",self.ops)
        if self.tag.startswith("dir_"):
            alt="nominal" if key=="supervised" else "supervised"
            b=-feedback(v@self.w[alt],"forcing_span",self.ops)
            a=direction(a,b)
        return a,q


@torch.no_grad()
def simulate(env,refine,x,fp,noise,weights,device="cpu",full=True,heartbeat=False):
    from .wave10.bank import energy,effort,finite,step
    from .wave10.telemetry import event_codes
    pde,ops,geometry=ph.operators(env,0,refine,device)
    w={k:v.to(device) for k,v in weights.items()}
    arms=cases(full)
    n,h=fp.shape[:2]
    coord=ops["arrays"][0]["coords"]
    m=len(coord)
    if x.shape!=(n,1,64,64) or noise.shape!=(n,h+1,m):
        raise ValueError("Mismatched inputs")
    controllers={i:Memory(ops,w,tag) for i,tag in enumerate(arms) if i}
    u=x.to(device).repeat(len(arms),1,1,1)
    cap=100.*energy(u).clamp_min(1.)
    prev=u.new_zeros(len(u),8)
    zero=torch.zeros_like(prev[:n])
    fp,noise=fp.to(device),noise.to(device)
    charge=u.new_zeros(len(u))
    data={}
    start=time.monotonic()
    j,k=arms.index("yoke_nominal"),arms.index("yoke_supervised")
    for t in range(h):
        actions=[zero]
        load=[zero]
        y,_=pde.observe_sparse(u,m,noise_std=0.,sensor_coords=coord,noise_override=noise[:,t].repeat(len(arms),1))
        for i,policy in controllers.items():
            sl=slice(i*n,(i+1)*n)
            a,q=policy.command(t,y[sl],prev[sl])
            actions.append(a)
            load.append(q)
        actions[j],actions[k]=yoke(actions[j],actions[k])
        q=torch.cat(load)
        a=torch.cat(actions)
        true=coefficients(fp[:,t])@ops["full"]
        nxt=step(pde,u,a,fp[:,t].repeat(len(arms),1))
        field,fee=energy(nxt),effort(a)
        cost=field+fee
        charge=charge+cost
        code=event_codes(y,None,None,a,nxt,charge)
        code[(code!=1)&~finite(q)]=3
        stats=dict(field=field,effort=fee,cost=cost,cumulative=charge,module=code,
                   physical_flag=~finite(nxt)|~charge.isfinite()|(field>cap),
                   readout_flag=~finite(q)|(q.abs()>100).any(1),action=a,action_norm=a.norm(dim=1),
                   saturation=(a.abs()>=1.2-1.e-5).float().mean(1),control_error=(q-true.repeat(len(arms),1)).norm(dim=1))
        for name,v in stats.items():
            data.setdefault(name,[]).append(v)
        u,prev=nxt,a
        if heartbeat and t%50==0:
            if device=="cuda":
                torch.cuda.synchronize()
            print("step",t,round(time.monotonic()-start,3),flush=True)
    trace={key:torch.stack(tensors,1).cpu() for key,tensors in data.items()}
    u=trace["effort"][j*n:(j+1)*n]
    v=trace["effort"][k*n:(k+1)*n]
    keep=torch.isfinite(u)&torch.isfinite(v)
    if not torch.allclose(u[keep],v[keep],atol=5.e-9,rtol=2.e-6):
        raise ValueError("Equal-effort check failed")
    excess=(u-v).abs()-(5.e-9+2.e-6*v.abs())
    worst=excess.masked_fill(~keep,-torch.inf).amax(1)
    if (worst>0.).any():
        raise ValueError("Identical effort tolerance exceeded")
    receipt=dict(pairs=n*h,unevaluable=int((~keep).sum()),
                 unevaluable_by_start=(~keep).sum(1).tolist(),
                 max_excess_by_start=[float(t) if math.isfinite(t) else None for t in worst],
                 max_finite_abs_error=float((u[keep]-v[keep]).abs().max()) if keep.any() else None)
    return trace,geometry,arms,receipt


@torch.no_grad()
def run(out,*,env,ds,n,refine,split,device,horizon):
    from .wave10.telemetry import list_finite,signed_first,summarize
    name=_device(device)
    w,source=build(env)
    x,fp,noise,seed=ph.inputs(env,ds,n,horizon,split)
    paths=hashes(dict(initial=x,noise=noise,forcing=fp))
    trace,geometry,arms,receipt=simulate(env,refine,x,fp,noise,w,device,split=="development",True)
    pde=ph.environment(ph.metadata(env),refine)
    z=trace["field"][:n]
    common=dict(env=env,ds=ds,n=n,horizon=horizon,input_id=ident(paths),zero=tensor_id(z),dt=pde.dt,
                substeps=pde.substeps,period=pde.dt*pde.substeps,device=device)
    bank=dict(**{k:v for k,v in common.items() if k!="zero"},pair_id=ident(common),
              eval_seed=seed,zero=z,offset=0)
    rows={}
    for i,tag in enumerate(arms):
        part={k:v[n*i:(i+1)*n] for k,v in trace.items()}
        m=summarize(part,bank)
        m.update(action_sha256=tensor_id(part["action"]),effort_sha256=tensor_id(part["effort"]),
                 first_readout=signed_first(part["readout_flag"]).tolist(),
                 privileged=tag.startswith("yoke_"),readout_l2=list_finite(part["control_error"].mean(1)),
                 mean_norm=list_finite(part["action_norm"].mean(1)))
        rows[tag]=m
    atomic(out/"trace.pt",dict(trace=trace,inputs=paths,labels=arms))
    return dict(common=common,rows=rows,device_name=name,design=geometry,yoke=receipt,inputs=paths,source=source,
                starts=[tensor_id(t) for t in x],evaluation_seed=seed)
