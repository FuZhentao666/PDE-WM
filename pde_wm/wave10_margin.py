"""Measured local margins and a privileged continuation on matched proposal rays."""
from __future__ import annotations

import os
from pathlib import Path
import time

import torch

from pde_wm import wave10_galerkin as spectral
from pde_wm import wave10_veto as source
from pde_wm.wave10.common import atomic, hashes, ident
from pde_wm.wave10.physical import _device
from pde_wm.wave10_galerkin import require

STUDY=Path(os.getenv("WAVE10_MARGIN_OUTPUT","outputs/wave10_margin"))
N,H=16,500
ENDS=(20,50,100,200,500)
SCALES=(0.,.25,.5,.75,1.)
SOURCES=("contrast","oracle")
METHODS=("local","half","full","continuation")
ARMS=tuple(f"{src}_{policy}" for src in SOURCES for policy in METHODS)
LABELS=("zero",*ARMS)
GAMMA=(0.,.5,1.,1.)*len(SOURCES)
FULL=(2,3,6,7)
LONG=(3,7)


def subset(bank,n=N):
    """Slice only after verifying the complete bank. Geometry is common."""
    require(len(bank["initial"])>=n>0,"Incomplete input bank")
    return {k:v[:n] if k in ("initial","noise","drive") else v for k,v in bank.items()}


def select(cost,distance,fee,tail,bad,gamma):
    """Final dimension is the ordered fraction. No future enters the immediate score."""
    saving=cost[...,:1]-cost
    margin=distance+fee
    tol=1.e-9*torch.maximum(cost,cost[...,:1]).clamp_min(1.)
    allowed=saving-gamma*margin>tol
    allowed[...,0]=True
    valid=torch.isfinite(cost+margin).all(-1)&~bad
    score=cost if tail is None else cost+tail
    if tail is not None:
        valid=valid&torch.isfinite(score).all(-1)
    selected=score.masked_fill(~allowed,float("inf")).argmin(-1)
    return torch.where(valid,selected,0),~valid


def evaluate(energy,distance,trial,invalid,tail,gamma,scales):
    # Leading axes are policy, start, optional period. Earlier inputs are float32.
    fee=.01*trial.double().square().mean(-1,keepdim=True)*scales.square()
    cost=energy+fee
    gm=gamma.reshape(-1,*([1]*(cost.ndim-1)))
    choice,bad=select(cost,distance,fee,None,invalid,gm)
    immediate=choice[list(FULL)]
    advanced,unavailable=select(cost[list(FULL)],distance[list(FULL)],fee[list(FULL)],tail,
                                invalid[list(FULL)],1.)
    # A nonfinite *diagnostic* continuation does not change an immediate branch.
    choice[list(LONG)]=advanced[1::2]
    bad[list(LONG)]=unavailable[1::2]
    return choice,bad,cost,fee,immediate,advanced,unavailable


def propose(w,j,obs,prev,reader,sites,mapping):
    """w is sampled on the original 64-square lattice. The next drive is not an input."""
    n=len(obs)
    b=len(METHODS)
    y=w[:b,...,sites[:,0],sites[:,1]].float()+obs.unsqueeze(0)
    y=y.reshape(b*n,-1)
    est,p=reader.update(j,y,torch.ones_like(y),prev[:b].reshape(b*n,-1))
    inspect=torch.cat([est,p,reader.memory[0]],-1)
    q=w[b:].reshape(b*n,-1).float()@mapping
    ctrl=torch.cat((p,q)).view(2*b,n,8)
    invalid=torch.cat((~torch.isfinite(inspect).all(-1)|~torch.isfinite(y).all(-1),
                       ~torch.isfinite(q).all(-1))).view(2*b,n)
    alarms=invalid|torch.cat(((inspect.abs()>100).any(-1),(q.abs()>100).any(-1))).view(2*b,n)
    return -.25*ctrl.clamp(-1.2,1.2),alarms,invalid


def advance(op,x,force,steps):
    for _ in range(steps):
        x=op.step(x,force)
    return x


@torch.no_grad()
def simulate(bank,env,scheme,reader,device="cuda",verbose=True):
    spec=source.settings(env,scheme)
    g,k,steps=(spec[key] for key in ("grid","cutoff","substeps"))
    op=spectral.FourierFlow(g,k,spec["reynolds"],spec["dt"],device)
    sites,mapping=(bank[key].to(device) for key in ("sites","original_readout"))
    drive,noise=(bank[key].transpose(0,1).contiguous().to(device) for key in ("drive","noise"))
    a,n,h,l=len(ARMS),len(bank["initial"]),len(drive),len(SCALES)
    zero=spectral.embed(bank["initial"],g).to(device)
    initial=op.energy(zero)[0].cpu()
    active=zero.expand(a,-1,-1,-1).contiguous()
    prev=torch.zeros(a,n,8,dtype=torch.float32,device=device)
    antennas=spectral.spatial_map(bank["jets"],g,device)
    forcing=spectral.spatial_map(spectral.forcing_basis(),g,device)
    flags=torch.tensor(GAMMA,dtype=torch.float64,device=device)
    scales=torch.tensor(SCALES,dtype=torch.float64,device=device)
    # The candidate axis precedes the start axis in the Fourier integrator.
    jobs=[]
    baseline=[]
    start=time.monotonic()
    def load(t):
        return spectral.linear_combination(drive[t],forcing,g)
    actual=load(0)
    for j in range(h):
        f=op.physical(active.flatten(0,1))[:,::g//64,::g//64].reshape(a,n,64,64)
        trial,latent,invalid=propose(f,j,noise[j],prev,reader,sites,mapping)
        safe=torch.where(invalid[...,None],0.,trial)
        u=(safe[:,None].double()*scales[None,:,None,None]).reshape(a*l*n,8)
        control=spectral.linear_combination(u,antennas,g)
        combined=actual.repeat(1+a*l,1,1)
        combined[n:]+=control
        init=active[:,None].expand(a,l,n,g,g//2+1).reshape(a*l*n,g,g//2+1)
        final=advance(op,torch.cat([zero,init]),combined,steps)
        zero=final[:n]
        baseline.append(op.energy(zero)[0])
        options=final[n:].reshape(a,l,n,g,-1)
        energy=op.energy(options)[0].transpose(1,2)
        distance=op.energy(options-options[:,:1])[0].transpose(1,2)
        if j+1<h:
            nxt=load(j+1)
            following=advance(op,options[list(FULL)].flatten(0,2),nxt.repeat(len(FULL)*l,1,1),steps)
            tail=op.energy(following)[0].reshape(len(FULL),l,n).transpose(1,2)
            actual=nxt
        else:
            tail=torch.zeros_like(energy[list(FULL)])
        chosen=evaluate(energy,distance,safe,invalid,tail,flags,scales)[0]
        indices=chosen[:,None,:,None,None].expand(-1,1,-1,g,g//2+1)
        active=options.gather(1,indices).squeeze(1)
        executed=safe.double()*scales[chosen][...,None]
        prev=executed.float()
        jobs.append(dict(energy=energy,distance=distance,tail=tail,trial=trial,choice=chosen,
                         executed=executed,latent=latent,invalid=invalid))
        if verbose and (j+1)%25==0:
            if device=="cuda":
                torch.cuda.synchronize()
            print("Decisions",j+1,"seconds",round(time.monotonic()-start,2),flush=True)
    return dict(initial=initial,zero=torch.stack(baseline,1).cpu(),
                **{k:torch.stack([v[k] for v in jobs],2).cpu() for k in jobs[0]})


def chosen(table,index):
    return table.gather(-1,index[...,None]).squeeze(-1)


def audit(trace,ends=ENDS):
    """Replay every discrete decision on CPU. Invalid entries remain in every denominator."""
    from pde_wm.wave10.telemetry import list_finite
    energy,distance,tail,trial,index,cmd,latent,invalid=(trace[k] for k in
        ("energy","distance","tail","trial","choice","executed","latent","invalid"))
    initial,zero=trace["initial"],trace["zero"]
    a,n,h=invalid.shape
    l=len(SCALES)
    require(a==len(ARMS) and tuple(sorted(set(ends)))==tuple(ends) and max(ends)==h and
            initial.shape==(n,) and zero.shape==(n,h) and trial.shape==cmd.shape==(a,n,h,8)
            and energy.shape==distance.shape==(a,n,h,l) and tail.shape==(len(FULL),n,h,l)
            and index.shape==latent.shape==invalid.shape and torch.isfinite(initial).all(),"Bad trace")
    require(index.dtype==torch.int64 and 0<=index.min() and index.max()<l and
            invalid.dtype==latent.dtype==torch.bool and
            energy.dtype==tail.dtype==distance.dtype==cmd.dtype==torch.float64,"Wrong decision representation")
    require(not (invalid&~latent).any() and tail[:,:,-1].eq(0).all(),"Invalid terminal data or alarms")
    for t in (zero,energy,distance,tail,initial):
        require((t[torch.isfinite(t)]>=0.).all(),"Negative energy")
    source.same(distance[...,0][torch.isfinite(energy[...,0])],
                torch.zeros_like(distance[...,0][torch.isfinite(energy[...,0])]),"Nonzero reference gap")
    scales=torch.tensor(SCALES,dtype=torch.float64)
    gamma=torch.tensor(GAMMA,dtype=torch.float64)
    safe=torch.where(invalid[...,None],0.,trial)
    require(torch.isfinite(safe).all() and safe.abs().max()<=.300001,"Invalid proposal")
    comp=evaluate(energy,distance,safe,invalid,tail,gamma,scales)
    want,bad,cost,fee,immediate,advanced,unavailable=comp
    require(torch.equal(index,want) and not (index[bad]!=0).any(),"Changed decision")
    source.same(cmd,safe.double()*scales[index][...,None],"Changed executed command")
    source.same(chosen(fee,index),.01*cmd.square().mean(-1),"Actuation cost",2.e-16)
    # At decision 1 all algorithms are evaluated on the same incoming state.
    for j in range(0,a,4):
        source.same(trial[j:j+4,:,0],trial[j:j+1,:,0].expand(4,-1,-1),"Unpaired first trials",2.e-6)
    source.same(energy[:,:,0,0],zero[:,0].expand(a,-1),"Unpaired first reference",1.e-10)
    charge=chosen(cost,index)
    s=cost[...,0]-charge
    b=chosen(distance+fee,index)
    slack=s-gamma[:,None,None]*b
    require((slack[~bad]>=0).all(),"Insufficient realized margin")
    current=cost[list(FULL)]
    change=chosen(current,advanced)-chosen(current,immediate)
    combined=current+tail
    profit=chosen(combined,immediate)-chosen(combined,advanced)
    require((change[~unavailable]>=0).all() and (profit[~unavailable]>=0).all(),
            "Same-state objective not minimized")
    field=torch.cat([zero[None],chosen(energy,index)])
    cumulative=torch.cat([zero[None],charge]).cumsum(-1)
    flags=torch.zeros(n,h,dtype=torch.bool)
    numeric=(~torch.isfinite(cumulative))|torch.cat([flags[None],bad])
    physical=(~torch.isfinite(cumulative))|(field>100*initial.clamp_min(1.)[None,:,None])
    monitor=torch.cat([flags[None],latent])
    result={}
    base=dict(instant=s,base=b,slack=slack,fee=chosen(fee,index),amplitude=scales[index],
              nonzero=cmd.abs().amax(-1).gt(0).double(),
              **{f"count{j}":index.eq(j).double() for j in range(l)})
    for i,name in enumerate(LABELS):
        r=dict(numerical=source.first_bad(numeric[i]).tolist(),physical=source.first_bad(physical[i]).tolist(),
               latent=source.first_bad(monitor[i]).tolist(),by_horizon={})
        j=i-1
        if j in FULL:
            f=FULL.index(j)
            r["next_bad"]=source.first_bad(unavailable[f]).tolist()
        for end in ends:
            row=dict(cost=list_finite(cumulative[i,:,end-1]))
            if i:
                for k,v in base.items():
                    row[k]=list_finite(v[j,:,:end].sum(-1))
            if j in FULL:
                # Only decisions whose next period lies in the scored prefix.
                stop=end-1
                for k,v in (("changed",advanced[f].ne(immediate[f]).double()),
                            ("regret",change[f]),("improvement",profit[f])):
                    row[k]=list_finite(v[:,:stop].sum(-1))
            r["by_horizon"][str(end)]=row
        result[name]=r
    rounds=(1+a*l)*n*h + len(FULL)*l*n*(h-1)
    return dict(initial=list_finite(initial),rows=result,trace=ident(hashes(trace)),
                periods=len(LABELS)*n*h,solver_branches=rounds)


def run(out,c,proof):
    device=_device("cuda")
    readers,sources=source.controllers(c["env"],c["train_ds"],c["seed"],"cuda")
    bank,info=source.inputs(c["env"],c["ds"],c["evaluation"])
    require(proof==dict(**info,sources=sources),"Complete parent inputs or fit changed")
    panel=subset(bank)
    trace=simulate(panel,c["env"],c["scheme"],readers["contrast"])
    report=audit(trace)
    atomic(out/"trace.pt",trace)
    return dict(**report,parent_id=proof["input_id"],input_id=ident(hashes(panel)),
                sources={"contrast":sources["contrast"]},device_name=device,
                physics=source.settings(c["env"],c["scheme"]))
