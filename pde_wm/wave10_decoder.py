"""Development interventions on feedback from a nominal phase decoder.

Only calibration uses fixed training streams. Inference accepts exactly the
sensor history and the previous executed action. Rows index independent paths.
"""
from __future__ import annotations

import math

import torch

from . import wave10_phase as phase
from .wave10.common import hashes,ident,tensor_id
from .wave10.forcing import feedback
from .wave10.load_filter import RIDGE, TAPS, _noise
from .wave10.observer import Causal

# A controlled ladder for self-feedback, amplitude and omitted dynamics.
MODES=("zero","inverse","raw","half_feedback","bounded_feedback","negative_feedback",
       "scale_half","scale_quarter","scale_eighth","scale_sixteenth","support","support_raw",
       "adaptive","adaptive_raw","adaptive_support","adaptive_bounded",
       "wiener1","wiener6","empirical1","empirical_raw1","empirical_raw6","frozen")


def renewal_corr(k):
    """Stationary limit of the multi-jump law. Only lags within one dwell."""
    if not 0<=k<=9:
        raise ValueError("Single-boundary formula applies only within nine decisions")
    angle=.4*math.pi
    gamma=-(math.sin(angle)/angle)*1.05**2/phase.AMP_SECOND
    return 1.-k*(1.-gamma)/11.5


def prior(z,native,taps):
    """Second moments under uniform phases, stationary dwell, independent nuisance.

    Flattening is sensor first, then chronological within each sensor. Position
    t-1 is the newest observed forcing. Target is the load at t.
    """
    if taps not in (1,TAPS):
        raise ValueError("Unregistered window")
    corr=z.new_tensor([[renewal_corr(abs(j-i)) for j in range(taps)] for i in range(taps)])
    lag=z.new_tensor([renewal_corr(taps-i) for i in range(taps)])
    xx=phase.VAR*torch.kron((z@z.T).contiguous(),corr)
    xy=phase.VAR*((z@native)[:,None,:]*lag[None,:,None]).reshape(-1,native.shape[1])
    return xx,xy


def conservative_signal(observed,nominal):
    """Closest Frobenius PSD excess over the proposed signal covariance."""
    mismatch=observed-nominal
    w,v=torch.linalg.eigh(.5*(mismatch+mismatch.T))
    return nominal+(v*w.clamp_min(0.)[None,:])@v.T


def weights(data,response,z,native,noise):
    """A common set of train-only windows for all linear ablations."""
    clean,valid,target,action=[data[k] for k in ("clean","valid","work","action")]
    if (valid[:,-1].any() or ((~valid[:,:-1])&valid[:,1:]).any() or valid.dtype!=torch.bool
        or clean.shape[:2]!=valid.shape or target.shape[:2]!=valid.shape
        or action.shape[:2]!=(clean.shape[0],clean.shape[1]-1)):
        raise ValueError("Inconsistent validity or forcing alignment")
    take=valid[:,TAPS:]
    count=int(take.sum())
    if count==0:
        raise ValueError("No complete calibration windows")
    m=clean.size(2)
    info={"training_windows":count}
    learned={}
    for raw in (False,True):
        size=m*TAPS
        xx=z.new_zeros(size,size)
        xy=z.new_zeros(size,8)
        for start in range(0,len(valid),32):
            r=slice(start,start+32)
            inc=clean[r].double().diff(dim=1)
            if not raw:
                inc-=action[r].double()@response
            x=inc.unfold(1,TAPS,1)[take[r]].reshape(-1,size)
            y=target[r,TAPS:][take[r]].double()
            if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
                raise ValueError("Nonfinite calibration pair in valid windows")
            xx.addmm_(x.T,x)
            xy.addmm_(x.T,y)
        xx/=count
        xy/=count
        for t in (1,TAPS):
            index=torch.arange(size) if t==TAPS else torch.arange(TAPS-1,size,TAPS)
            x=xx[index,:][:,index]
            obs=x+_noise(m,noise)[index,:][:,index]
            ridge=RIDGE*max(1.e-12,float(obs.diagonal().mean()))
            A=obs+torch.eye(len(obs),dtype=torch.double)*ridge
            key=("empirical_raw" if raw else "empirical")+str(t)
            learned[key]=torch.linalg.solve(A,xy[index]).float()
            if not raw:
                # Withhold all load labels when computing the Wiener coefficients.
                assumed,cross=prior(z,native,t)
                adjusted=A+conservative_signal(x,assumed)-x
                learned["wiener"+str(t)]=torch.linalg.solve(adjusted,cross).float()
                info["taps"+str(t)]=dict(ridge=ridge,signal_trace=float(torch.trace(assumed)),
                     residual_trace=float(torch.trace(x-assumed)),train_second_moment=tensor_id(x),
                     correction=float((adjusted-A).norm()/A.norm()),condition=float(torch.linalg.cond(adjusted)))
    return learned,info


def radius(response,w):
    """Spectral radius of the linear action recurrence given fixed observations."""
    if w.shape[0]%response.shape[1]:
        raise ValueError("Unbalanced lag coefficients")
    m=response.shape[1]
    u=response.shape[0]
    taps=w.shape[0]//m
    # Column vector convention for the companion, newest action first.
    coeff=response.double()@w.double().view(m,taps,u).reshape(m,-1)
    top=coeff.view(u,taps,u).flip(1).permute(2,1,0).reshape(u,-1)
    comp=torch.cat((top,torch.eye((taps-1)*u,taps*u,dtype=w.dtype).double()),dim=0)
    return float(torch.linalg.eigvals(comp).abs().max())


def prepare(env,ds,device="cpu"):
    from .wave10.load_filter import restore_observer
    from .wave10.observer import labels
    nominal,ops,_=phase.operators(env,0)
    z,base=phase.harmonic_decoder(nominal,phase.metadata(env))
    native=ops["native"].double()
    response=ops["arrays"][0]["response"].double()
    data,_,_,stream,anchor,noise=labels(env,ds,"forcing","cosine_grid")
    frozen,provenance=restore_observer(env,ds,42,"load_filter","forcing","cosine_grid","cpu")
    if not torch.equal(response.float(),frozen.response) or anchor!=provenance["anchor_id"]:
        raise ValueError("Development geometry mismatch")
    w,report=weights(data,response,z,native,noise)
    reg=frozen.weight.double()@frozen.directions.double()
    if not torch.allclose(w["empirical6"].double(),reg,atol=3.e-6,rtol=3.e-5):
        raise ValueError("Six-tap calibration does not reproduce the exact matched filter")
    corr=base@native
    self_disturbance=response@corr
    max_norm=float(torch.linalg.matrix_norm(self_disturbance,ord=2))
    contraction=min(1.,.8/max_norm)
    report.update(frozen_id=provenance["state_id"],training_data=ds,anchor=anchor,stream=stream,
                  sensor_id=tensor_id(ops["arrays"][0]["coords"]),weights=hashes(w),
                  operator_2norm=max_norm,bounded_previous=contraction,
                  radii={"inverse":radius(response,corr),"bounded_feedback":radius(contraction*response,corr),
                         **{k:radius(response if "raw" not in k else 0*response,v) for k,v in w.items()}},
                  renewal=[renewal_corr(i) for i in range(TAPS+1)])
    report["id"]=ident(report)
    return dict(w={k:v.to(device) for k,v in w.items()},frozen=frozen.to(device),contraction=contraction),report


class Decoder:
    """Evaluate controlled changes to a single action rule."""
    def __init__(self,mode,env,ops,prepared):
        if mode not in MODES or mode=="zero":
            raise ValueError("Unexpected policy")
        self.ops=ops
        self.mode=mode
        self.response=ops["arrays"][0]["response"]
        self.w=prepared["w"].get(mode)
        self.buffer=None
        self.last=None
        self.prev_gain=1.
        if "raw" in mode:
            self.prev_gain=0.
        elif mode=="half_feedback":
            self.prev_gain=.5
        elif mode=="negative_feedback":
            self.prev_gain=-1.
        elif mode in ("bounded_feedback","adaptive_bounded"):
            self.prev_gain=prepared["contraction"]
        self.scale={"scale_half":.5,"scale_quarter":.25,"scale_eighth":.125,
                    "scale_sixteenth":.0625}.get(mode,1.)
        self.sigma2=2*phase.metadata(env)["noise_std"]**2
        if mode=="frozen":
            self.frozen=Causal(prepared["frozen"])
        if mode.startswith("adaptive"):
            z,_=phase.harmonic_decoder(phase.environment(phase.metadata(env)),phase.metadata(env))
            lam,v=torch.linalg.eigh(z.T@z)
            # Q has two orthonormal columns spanning the forcing sampled at the sites.
            q=(z@v)/lam.sqrt()
            self.q,self.v,self.lam=(a.to(self.response) for a in (q,v,lam))

    def deploy(self,t,y,previous):
        if self.mode=="frozen":
            _,load=self.frozen.update(t,y,torch.ones_like(y),previous)
        elif self.last is None:
            if t:
                raise ValueError("History is not initialized")
            load=torch.zeros_like(previous)
        else:
            d=y-self.last
            if self.prev_gain:
                d=d-(previous*self.prev_gain)@self.response
            if self.w is not None:
                if self.w.shape[0]==y.size(1):
                    load=d@self.w
                else:
                    if self.buffer is None:
                        self.buffer=d.new_zeros(len(d),d.size(1),TAPS)
                    self.buffer=torch.cat((self.buffer[:,:,1:],d[:,:,None]),dim=2)
                    load=self.buffer.flatten(1)@self.w
            else:
                if self.mode.startswith("adaptive"):
                    a=d@self.q
                    residual=d-a@self.q.T
                    variance=residual.square().sum(1,keepdim=True)/(d.size(1)-2)
                    estimate=(a*self.lam.sqrt()/(self.lam+variance.clamp_min(self.sigma2)/phase.VAR))@self.v.T
                else:
                    estimate=d@self.ops["decode"]
                if self.mode in ("support","support_raw","adaptive_support"):
                    estimate=estimate.clamp(-1.3,1.3)
                load=estimate@self.ops["native"]
        self.last=y
        action=-self.scale*feedback(load,"forcing_span",self.ops)
        return action,load


@torch.no_grad()
def run(out,*,env,ds,n,horizon,refine,device):
    import time
    from .wave10.telemetry import event_codes,summarize,list_finite,signed_first
    from .wave10.bank import energy,effort,finite
    from .wave10.panel import advance
    from .wave10.common import atomic
    if ds not in (42,202709) or (n,horizon)!=(64,500) or refine not in (2,4):
        raise ValueError("Development only")
    name=phase._device(device)
    x,fp,noise,seed=phase.inputs(env,ds,n,horizon,"development")
    paths=hashes(dict(initial=x,forcing=fp,noise=noise))
    pde,ops,design=phase.operators(env,0,refine,device)
    start=time.monotonic()
    prepared,cal=prepare(env,phase.TRAIN_DS,device)
    print("calibrated",cal["id"],round(time.monotonic()-start,3),flush=True)
    arms=list(MODES)
    assert len(arms)==22
    agents=[Decoder(tag,env,ops,prepared) for tag in arms[1:]]
    noise,fp=noise.to(device),fp.to(device)
    u=x.to(device).repeat(len(arms),1,1,1)
    a=u.new_zeros(len(u),8)
    cap=100*energy(u).clamp_min(1.)
    accum=u.new_zeros(len(u))
    zero=torch.zeros_like(a[:n])
    series={}
    coords=ops["arrays"][0]["coords"]
    m=len(coords)
    threshold=agent_limit(a,arms,n)
    for t in range(horizon):
        y,_=pde.observe_sparse(u,m,noise_std=0.,sensor_coords=coords,noise_override=noise[:,t].repeat(len(arms),1))
        f=[(zero,zero)]
        for j,agent in enumerate(agents,1):
            rows=slice(j*n,(j+1)*n)
            f.append(agent.deploy(t,y[rows],a[rows]))
        a1,q=[torch.cat(v) for v in zip(*f)]
        truth=(phase.coefficients(fp[:,t])@ops["full"]).repeat(len(arms),1)
        u1=advance(pde,u,a1,fp[:,t].repeat(len(arms),1),None,11*n)
        e,fee=energy(u1),effort(a1)
        accum+=e+fee
        code=event_codes(y,None,None,a1,u1,accum)
        code[(code!=1)&~finite(q)]=3
        current=dict(field=e,effort=fee,cost=e+fee,cumulative=accum.clone(),action=a1,
                     action_norm=a1.norm(dim=1),action_change=(a1-a).norm(dim=1),
                     saturation=(a1.abs()>=threshold-1.e-5).float().mean(1),
                     physical_flag=~finite(u1)|~accum.isfinite()|(e>cap),
                     readout_flag=~finite(q)|(q.abs()>100).any(1),module=code,
                     control_error=(q-truth).norm(dim=1),readout=q.norm(dim=1))
        for k,v in current.items():
            series.setdefault(k,[]).append(v)
        u,a=u1,a1
        if t%50==0:
            if device=="cuda":
                torch.cuda.synchronize()
            print("step",t,round(time.monotonic()-start,3),flush=True)
    trace={k:torch.stack(v,1).cpu() for k,v in series.items()}
    base=trace["field"][:n]
    common=dict(env=env,ds=ds,input_id=ident(paths),zero=tensor_id(base),dt=pde.dt,substeps=pde.substeps,
                period=pde.dt*pde.substeps,n=n,horizon=horizon,device=device)
    bank=dict(**{k:v for k,v in common.items() if k!="zero"},pair_id=ident(common),offset=0,eval_seed=seed,zero=base)
    result={}
    for j,tag in enumerate(arms):
        seg={k:v[j*n:(j+1)*n] for k,v in trace.items()}
        res=summarize(seg,bank)
        res.update(first_readout=signed_first(seg["readout_flag"]).tolist(),
                   action_sha256=tensor_id(seg["action"]),readout_l2=list_finite(seg["control_error"].mean(1)),
                   mean_norm=list_finite(seg["action_norm"].mean(1)),readout_norm=list_finite(seg["readout"].mean(1)),
                   privileged=False)
        result[tag]=res
    atomic(out/"trace.pt",dict(trace=trace,labels=arms,inputs=paths))
    return dict(common=common,rows=result,design=design,source=cal,inputs=paths,device_name=name,
                starts=[tensor_id(v) for v in x],evaluation_seed=seed)


def agent_limit(ref,arms,n):
    scale={"scale_half":.5,"scale_quarter":.25,"scale_eighth":.125,"scale_sixteenth":.0625}
    bound=ref.new_tensor([1.2*scale.get(k,1.) for k in arms])
    return bound.repeat_interleave(n).view(-1,1)
