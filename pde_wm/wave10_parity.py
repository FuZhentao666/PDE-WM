"""Locked-weight tests of phase, proximity, orientation and effort.

Moving an array does not permute its readout channels. A known response
correction is distinguished from leaving even that matrix unchanged.
"""
from __future__ import annotations

import math
import time

import torch

from . import wave10_phase as ph
from .wave10.common import atomic,environment,hashes,ident,tensor_id
from .wave10.bank import energy,effort,finite
from .wave10.forcing import coefficients,feedback
from .wave10.load_filter import restore_observer
from .wave10.panel import advance
from .wave10.physical import _device,actuator,maps
from .wave10.telemetry import event_codes,list_finite,signed_first,summarize

LAGS=(0,2,3,4,8)
EXTRA=("fixed_cross","corrected_pi","reverse","oracle","half","opposed")


def layout(jet,screen):
    if jet not in ph.ACTUATORS:
        raise ValueError("Unregistered jets")
    # Ordered absolute shifts for the physical coordinate hash, independent
    # of the intervention labels and of training quality.
    indices=list(range(21)) if screen else sorted({0,4,jet+2,jet+3,jet+8,jet+16})
    arms=["zero",*[f"g{g}" for g in indices],*EXTRA,*[f"lag{g}" for g in LAGS]]
    return indices,arms


def operators(env,jet,refine,device,screen):
    pde,ops,ref=ph.operators(env,jet,refine,"cpu")
    meta=ph.metadata(env)
    # For a frozen-policy comparison across the two designs also hold fixed
    # the nominal *original* actuator response despite moving the hardware.
    coords=ph.points(meta,0)
    base=actuator(environment(meta,refine))[:,64*coords[:,0]+coords[:,1]].contiguous()
    indices,arms=layout(jet,screen)
    ref["fixed_response"]=tensor_id(base)
    h=maps(pde)[1]
    ref["control_metric"]=h.tolist()
    for g in indices:
        pos=ph.points(meta,g)
        response=actuator(pde)[:,64*pos[:,0]+pos[:,1]].contiguous()
        if len(torch.unique(pos,dim=0))!=meta["num_sensors"]:
            raise ValueError("Repeated point in sensing array")
        response_id=tensor_id(response)
        if g==jet and not torch.equal(base,response):
            raise ValueError("Joint translation failed")
        ref["arrays"][str(g)]=dict(points=pos.tolist(),ids=tensor_id(pos),response=response_id,
             displacement=g-jet,phase_rad=2.*math.pi*float(pde.kf)*(g-jet)/64,
             distance_from_base=float((response-base).norm()/base.norm()))
        ops["arrays"][g]=dict(coords=pos.to(device),response=response.to(device))
    for k in ("native","full","forcing_span","decode"):
        ops[k]=ops[k].to(device)
    ops["H"]=h.to(device)
    ops["original"]=base.to(device)
    return pde.to(device),ops,ref,arms


class Flow:
    """One history per policy, including separate closed-loop sign controls."""
    def __init__(self,tag,jet,ops,net):
        self.sign=1.
        arrays=ops
        if tag.startswith("g"):
            self.g=int(tag[1:])
        elif tag=="corrected_pi":
            self.g=jet+8
            self.sign=-1.
        elif tag=="opposed":
            self.g=jet
            self.sign=-1.
        elif tag=="half":
            self.g=jet
            self.sign=.5
        elif tag=="fixed_cross":
            self.g=4-jet
            arrays=dict(ops,arrays={self.g:{"response":ops["original"]}})
        else:
            raise ValueError(tag)
        self.coords=ops["arrays"][self.g]["coords"]
        self.solver=ph.SparseRule("frozen",self.g,arrays,net)

    def decide(self,pde,t,u,noise,prev):
        y,_=pde.observe_sparse(u,len(self.coords),noise_std=0.,sensor_coords=self.coords,noise_override=noise)
        a,p=self.solver.act(t,y,prev)
        return self.sign*a,self.sign*p,y


def regular(tag):
    return tag.startswith("g") or tag in ("corrected_pi","fixed_cross","opposed","half")


@torch.no_grad()
def simulate(env,jet,refine,x,fp,noise,net,device="cpu",screen=True,heartbeat=False):
    pde,ops,design,arms=operators(env,jet,refine,device,screen)
    n,h=fp.shape[:2]
    if x.shape!=(n,1,64,64) or noise.shape!=(n,h+1,ph.metadata(env)["num_sensors"]):
        raise ValueError("Mismatched physical inputs")
    agents={i:Flow(tag,jet,ops,net) for i,tag in enumerate(arms) if regular(tag)}
    lagop={g:ph.measured_components(g+jet).T.contiguous().to(device=device,dtype=x.dtype) for g in LAGS}
    u=x.to(device).repeat(len(arms),1,1,1)
    cap=100.*energy(u).clamp_min(1.)
    prev=u.new_zeros(len(u),8)
    zero=torch.zeros_like(prev[:n])
    fp,noise=fp.to(device),noise.to(device)
    charge=u.new_zeros(len(u))
    traces={}
    start=time.monotonic()
    for t in range(h):
        actions={"zero":zero}
        estimates={"zero":zero}
        observed=torch.ones(len(u),dtype=torch.bool,device=device)
        for i,agent in agents.items():
            sl=slice(i*n,(i+1)*n)
            a,q,y=agent.decide(pde,t,u[sl],noise[:,t],prev[sl])
            actions[arms[i]]=a
            estimates[arms[i]]=q
            observed[sl]=finite(y)
        # Only the replay and privileged references use data from outside
        # their own observation channels. No deployed decision depends on them.
        actions["reverse"]=-actions[f"g{jet}"]
        estimates["reverse"]=-estimates[f"g{jet}"]
        true=coefficients(fp[:,t])@ops["full"]
        actions["oracle"]=-feedback(true,"forcing_span",ops)
        estimates["oracle"]=true
        for g in LAGS:
            q=coefficients(fp[:,t-1])@lagop[g]@ops["native"] if t else zero
            actions[f"lag{g}"]=-feedback(q,"forcing_span",ops)
            estimates[f"lag{g}"]=q
        q=torch.cat([estimates[tag] for tag in arms])
        a=torch.cat([actions[tag] for tag in arms])
        # Keep the screen's batch extent comparable with the eleven-arm pilot.
        chunk=11*n if screen else None
        nxt=advance(pde,u,a,fp[:,t].repeat(len(arms),1),None,chunk)
        field,fee=energy(nxt),effort(a)
        cost=field+fee
        charge=charge+cost
        code=event_codes(None,None,None,a,nxt,charge)
        code[~finite(q)]=3
        code[~observed]=1
        correct=true.repeat(len(arms),1)
        # Nominal saving on the forcing increment only. No interpretation as
        # realized one-step saving or closed-loop return is assumed.
        proxy=-(a@ops["H"]*(a+2.*correct)).sum(1)
        stats=dict(field=field,effort=fee,cost=cost,cumulative=charge,module=code,
                   physical_flag=~finite(nxt)|~charge.isfinite()|(field>cap),
                   readout_flag=~finite(q)|(q.abs()>100).any(1),action=a,action_norm=a.norm(dim=1),
                   saturation=(a.abs()>=1.2-1.e-5).float().mean(1),
                   control_error=(q-correct).norm(dim=1),proxy=proxy)
        for k,v in stats.items():
            traces.setdefault(k,[]).append(v)
        u,prev=nxt,a
        if heartbeat and t%50==0:
            if device=="cuda":
                torch.cuda.synchronize()
            print("step",t,round(time.monotonic()-start,3),flush=True)
    series={k:torch.stack(v,1).cpu() for k,v in traces.items()}
    def segment(k,tag):
        idx=arms.index(tag)
        return series[k][idx*n:(idx+1)*n]
    for k,s in (("action",-1.),("effort",1.)):
        src=segment(k,f"g{jet}")
        ref=segment(k,"reverse")
        if not torch.all((s*src==ref)|(src.isnan()&ref.isnan())):
            raise ValueError("Unequal action budget in the sign replay")
    proof=dict(negated_source=tensor_id(-segment("action",f"g{jet}")),
               exact_effort=tensor_id(segment("effort",f"g{jet}")))
    return series,design,arms,proof


@torch.no_grad()
def run(out,*,env,ds,jet,n,refine,split,device,horizon):
    if split not in ("development","independent"):
        raise ValueError(split)
    screen=split=="development"
    name=_device(device)
    frozen,source=restore_observer(env,42,42,"load_filter","forcing","cosine_grid",device)
    if source["state_id"]!=ph.FROZEN_IDS[env]:
        raise ValueError("Not the locked training weight")
    x,fp,noise,seed=ph.inputs(env,ds,n,horizon,split)
    paths=hashes(dict(initial=x,noise=noise,forcing=fp))
    series,design,arms,proof=simulate(env,jet,refine,x,fp,noise,frozen,device,screen,True)
    pde=environment(ph.metadata(env),refine)
    z=series["field"][:n]
    common=dict(env=env,ds=ds,n=n,horizon=horizon,input_id=ident(paths),zero=tensor_id(z),dt=pde.dt,
                substeps=pde.substeps,period=pde.dt*pde.substeps,device=device)
    bank=dict(**{k:v for k,v in common.items() if k!="zero"},pair_id=ident(common),
              eval_seed=seed,zero=z,offset=0)
    rows={}
    for i,tag in enumerate(arms):
        part={k:v[n*i:(i+1)*n] for k,v in series.items()}
        m=summarize(part,bank)
        m.update(action_sha256=tensor_id(part["action"]),effort_sha256=tensor_id(part["effort"]),
                 first_readout=signed_first(part["readout_flag"]).tolist(),
                 privileged=not (regular(tag) or tag=="zero"),readout_l2=list_finite(part["control_error"].mean(1)),
                 mean_norm=list_finite(part["action_norm"].mean(1)),nominal_saving=list_finite(part["proxy"].mean(1)))
        rows[tag]=m
    atomic(out/"trace.pt",dict(trace=series,inputs=paths,labels=arms))
    return dict(common=common,rows=rows,device_name=name,design=design,replay=proof,inputs=paths,source=source,
                starts=[tensor_id(t) for t in x],evaluation_seed=seed)
