"""Direction-only check locked at the first multi-jump event.

A single first action followed by zero in both paths. No future force enters
the conditional signed slope or its sufficient sign test. Measuring the
difference at the jump requires a privileged paired field.
"""
from __future__ import annotations
import math
import time
import torch
from pde_wm.wave10_risk_panels import Panel,v,s,input_bank
from pde_wm.wave10.common import hashes

KAPPA=-math.sin(.4*math.pi)/(.4*math.pi)
BAND=.4*math.pi+2.e-5  # guard around documented float32 angular support
LOW,HIGH=.8-2.e-6,1.3+2.e-6
INTERVALS=(1,2,4,8)


def config(group):
    assert group in ("jumptrial","jump","jumpfine")
    short=group=="jumptrial"
    jobs=[]
    for j in range(1 if short else 3):
        for i,e in enumerate(("turb","jets")):
            ds=458623103+1000003*i+239*j+5003*short
            jobs.append(dict(stage="jump",env=e,fit=j,proposal="contrast",variant="base",
                 scheme="fine" if group=="jumpfine" else "low",horizon=20,n=16 if short else 64,
                 initial=ds,noise=ds+20000023))
    return jobs


def estimate(components,initial):
    """Return interval over any two supported rotations and common amplitude.

    The conditional mean uses independent continuous uniform draws, before
    machine rounding of the random schedule. Only the sign test uses BAND.
    """
    w=initial.reshape(*initial.shape[:-1],2,2)
    p=components.reshape_as(w)
    unit=w/w.norm(dim=-1,keepdim=True)
    c=(unit*p).sum(-1)
    d=unit[...,0]*p[...,1]-unit[...,1]*p[...,0]
    a,b=-2*c,-(1+math.cos(BAND))*c
    radius=d.abs()*math.sin(BAND)
    lo=(torch.minimum(a,b)-radius).sum(-1)
    hi=(torch.maximum(a,b)+radius).sum(-1)
    lo=torch.minimum(lo*LOW,lo*HIGH)
    hi=torch.maximum(hi*LOW,hi*HIGH)
    mu=(KAPPA-1)*1.05*c.sum(-1)
    tol=1.e-11*(1+p.abs().sum((-1,-2)))
    sign=(lo>tol).long()-(hi<-tol).long()
    return dict(along=c,normal=d,mean=mu,lower=lo-tol,upper=hi+tol,sign=sign)


def slope(op,delta,source):
    return v.inner(op,delta[None],source[:,None]).T.contiguous()


def contrast(energy):
    return energy[:,1]-energy[:,0]


@torch.no_grad()
def execute(c,device="cuda"):
    tic=time.monotonic()
    p=Panel(c,device)
    n=p.n
    op=p.op
    assert c["horizon"]>=20 and c["variant"]=="base"
    bank,identity=input_bank(c)
    assert identity==p.proof
    theta=bank["drive"].to(device)
    changed=(theta[:,1:]-theta[:,:1]).abs().amax(-1)>.0001
    switch=changed.int().argmax(1)+1
    assert ((switch>=7)&(switch<=12)).all()
    source=s.embed(s.forcing_basis(),p.g).to(device)
    initial=theta[:,0]
    _,_,_,action,latent,bad,_=p.observe(0,p.init,torch.zeros(n,8,device=device),"contrast")
    nominal=p.force_action(action)*p.spec["period"]
    known=estimate(slope(op,nominal,source),initial)
    x=p.init.repeat(2,1,1)
    threshold=100*p.initial.clamp_min(1.)
    before=[]
    for t in range(12):
        f=p.force[0].repeat(2,1,1)
        if not t:
            f[n:]+=p.force_action(action)
        z=p.advance(x,f)
        x=torch.where((switch>t).repeat(2)[:,None,None],z,x)
        before.append(op.energy(x)[0].view(2,n))
    before=torch.stack(before)
    pre_alarm=(before>threshold).any((0,1))
    pre_bad=bad|~torch.isfinite(before).all((0,1))
    delta=x[n:]-x[:n]
    component=slope(op,delta,source)
    prior=estimate(component,initial)
    fee=.01*action.square().mean(-1)
    pre_diff=before[:,1]-before[:,0]
    local=pre_diff[0]+fee
    pre_cost=torch.where(torch.arange(12,device=device)[:,None]<switch,pre_diff,0.).sum(0)+fee
    # Access to the actual replacement force starts only after the decision.
    index=torch.arange(n,device=device)
    after=theta[index,switch]
    assert (after[:,None]==theta[index[:,None],switch[:,None]+torch.arange(8,device=device)]).all()
    mag=after[:,:2].norm(dim=1,keepdim=True)
    held=initial/initial[:,:2].norm(dim=1,keepdim=True)*mag
    assert ((mag>=LOW)&(mag<=HIGH)).all()
    torch.testing.assert_close(after.norm(dim=1),held.norm(dim=1),atol=1.e-12,rtol=1.e-12)
    phi=after.reshape(n,2,2)/mag[...,None]
    origin=initial.reshape(n,2,2)
    rotation=(phi*origin/origin.norm(dim=2,keepdim=True)).sum(-1)
    assert (rotation<=-math.cos(BAND)).all()
    channels=torch.stack([after,held,after*.5,held*.5])
    drive=s.linear_combination(channels.flatten(0,1),s.spatial_map(s.forcing_basis(),p.g,device),p.g)
    drive=drive.view(4,n,p.g,-1)
    jump=v.inner(op,delta,drive[0]-drive[1])
    # Independently evaluate both energy derivatives through the full nonlinear RHS.
    raw=x.view(2,n,p.g,-1).repeat(4,1,1,1)
    force=drive[:,None].expand(-1,2,-1,-1,-1).flatten(0,2)
    rhs=op.rhs(raw.flatten(0,1),force)
    rates=v.inner(op,raw.flatten(0,1),rhs).view(4,2,n)
    gap=(rates[:,1]-rates[:,0])
    pre_bad|=~torch.isfinite(component).all(1)|~torch.isfinite(prior["lower"]+prior["upper"])
    good=~pre_bad & torch.isfinite(gap).all(0) & torch.isfinite(jump)
    for test in (gap[0]-gap[1],2*(gap[2]-gap[3]),((after-held)*component).sum(-1)):
        torch.testing.assert_close(test[good],jump[good],atol=3.e-10,rtol=1.e-9)
    outside=good&((jump<prior["lower"])|(jump>prior["upper"]))
    measured=[]
    pair=raw.flatten(0,1)
    for t in range(8):
        pair=p.advance(pair,force)
        measured.append(op.energy(pair)[0].view(4,2,n))
    post=torch.stack(measured)
    post_alarm=(post>threshold).any((0,1,2))
    valid_step=torch.isfinite(post).all(2)
    future_good=torch.stack((valid_step[:,0]&valid_step[:,1],valid_step[:,2]&valid_step[:,3]),1)
    future_good=(~future_good).int().cumsum(0).eq(0)&(~pre_bad)[None,None]
    invalid=~good|~future_good[-1].all(0)
    sure=prior["sign"].ne(0)&~pre_bad
    wrong=sure&good&(prior["sign"]*jump<=0)
    data=dict(switch=switch,action=action,fee=fee,initial=initial,post_force=after,
              component=component,rotation=rotation,prior_delta=op.energy(delta)[0],
              local=local,pre_cost=pre_cost,pre_energy=before,rate=gap,actual=jump,energy=post,
              alarm=pre_alarm|post_alarm|latent,invalid=invalid,pre_invalid=pre_bad,
              rate_valid=good,future_valid=future_good,wrong=wrong,outside=outside,
              **prior,**{"nominal_"+k:q for k,q in known.items()})
    result={k:value.cpu() for k,value in data.items()}
    if c.get("role")!="confirmation":
        print("jump",int(sure.sum()),int(wrong.sum()),flush=True)
    meta=dict(**p.info, invalid=int(invalid.sum()), alerts=int(data["alarm"].sum()),
              certified=int(sure.sum()), wrong=int(wrong.sum()),outside=int(outside.sum()),
              unknown=int((sure&~good).sum()),
              hashes_result=hashes(result),period_steps=n*(12*2+4*2*8),
              kappa=KAPPA,band=BAND,seconds=time.monotonic()-tic)
    return result,meta
