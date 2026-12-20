"""Risk study v1. Exact paid-prefix and zero-continuation triangle, development only."""
from __future__ import annotations
import time
import torch
from pde_wm import wave10_veto as v, wave10_galerkin as s, wave10_margin as margin
from pde_wm.wave10.common import hashes, ident

METRICS=("base","paid","alignment","square","slow_align","slow_square","load_projection")
VARIANTS=("base","damping","weaker","hold","weak_transport","layout")


class Flow(s.FourierFlow):
    def __init__(self,spec,device,variant):
        re=spec["reynolds"]/(2 if variant=="damping" else 1)
        super().__init__(spec["grid"],spec["cutoff"],re,spec["dt"],device)
        self.transport=.75 if variant=="weak_transport" else 1.
        self.slow=self.visc.abs()*re<=16.000001
    def rhs(self,w,f):
        return self.transport*self.nonlinear(w)+w*self.visc+f


def pair_terms(op,free,drive):
    base,paid=free[:-1],free[1:]
    d=paid-base
    a=2*op.weight*(d.real*base.real+d.imag*base.imag)
    q=op.weight*v.squared(d)
    total=lambda x:x.sum((-1,-2))
    return torch.stack((op.energy(base)[0],op.energy(paid)[0],total(a),total(q),
                        total(a*op.slow),total(q*op.slow),v.inner(op,d,drive)),dim=-1)


def check(result):
    """Charge each edge in the free continuation tree exactly once."""
    pair=result["paired"].double()
    h,hh,n,_=pair.shape
    assert h==hh
    times=torch.arange(h)
    future=times[:,None]>=times[None,:]
    fee=result["fee"]
    e,z,a,q=pair[...,:4].unbind(-1)
    paid=result["energy"]+fee
    null=result["zero"]
    assert torch.allclose(fee,.01*result["executed"].double().square().mean(-1),equal_nan=True)
    assert torch.allclose(result["energy"],z[times,times],equal_nan=True)
    assert torch.allclose(e[:,0],null,equal_nan=True)
    assert torch.allclose(z[:,:-1][future[:,1:]],e[:,1:][future[:,1:]],equal_nan=True)
    valid=torch.isfinite(pair[future]).all(-1).all(0)&torch.isfinite(fee).all(0)&~result["bad"].any(0)
    error={}
    if bool(valid.any()):
        delta=(a+q)[:,:,valid]
        assert torch.allclose(delta,z[:,:,valid]-e[:,:,valid],atol=1.e-9,rtol=2.e-10)
        diff=(paid-null).sum(0)[valid]
        for m in sorted(set((1,2,4,8,16,h))):
            mask=(times[:,None]-times[None,:])<m
            tail=delta.masked_fill(mask[...,None],0).sum(0)
            savings=-(delta.masked_fill(~mask[...,None],0).sum(0)+fee[:,valid])
            if m>=h:
                assert not tail.any()
            test=(tail-savings).sum(0)
            assert torch.allclose(diff,test,rtol=2.e-10,atol=2.e-8)
            error[str(m)]=float((diff-test).abs().max())
        if result["policy"]=="veto":
            assert ((z[times,times]+fee-e[times,times])[:,valid]<=1.e-10).all()
    gain=100*(null.sum(0)-paid.sum(0))/null.sum(0)
    bad_gain=~torch.isfinite(gain)|(null.sum(0)<=0)|result["bad"].any(0)
    return dict(starts=n,horizon=h,invalid_gain=int(bad_gain.sum()),invalid_tree=int((~valid).sum()),
                errors=error,losses=int(((gain<0)&~bad_gain).sum()),
                gain=None if bad_gain.any() else float(gain.mean()),alerts=int(result["alarm"].any(0).sum()),
                accepted=int(result["executed"].abs().sum(-1).gt(0).sum()))

@torch.no_grad()
def execute(config,device="cuda"):
    env,scheme,policy,proposal,variant=(config[x] for x in ("env","scheme","policy","proposal","variant"))
    assert variant in VARIANTS and policy in ("veto","raw","zero")
    h,n=config["horizon"],config["n"]
    bank,proof=v.inputs(env,config["initial"],config["noise"],n,h)
    readers,ids=v.controllers(env,*v.SOURCES[config["fit"]],device)
    spec=v.settings(env,scheme)
    op=Flow(spec,device,variant)
    g=op.n
    w=s.embed(bank["initial"],g).to(device)
    initial=op.energy(w)[0]
    sites,readout=bank["sites"].to(device),bank["original_readout"].to(device)
    if variant=="layout":
        sites=(sites+sites.new_tensor([5,7]))%64
    drive=bank["drive"].transpose(0,1).contiguous()
    if variant=="weaker":
        drive=drive*.5
    if variant=="hold":
        drive=drive[:1].expand_as(drive)
    source=s.spatial_map(s.forcing_basis(),g,device)
    maps=s.spatial_map(bank["jets"],g,device)
    force=s.linear_combination(drive.reshape(-1,4).to(device),source,g).reshape(h,n,g,-1)
    noise=bank["noise"].transpose(0,1).contiguous().to(device)
    free=w.unsqueeze(0)
    previous=torch.zeros(n,8,device=device)
    reader=readers[proposal] if proposal!="oracle" else None
    paired=torch.zeros(h,h,n,len(METRICS),device=device,dtype=torch.float64)
    log=[]
    start=time.monotonic()
    for t in range(h):
        field=op.physical(free[-1])[:,::g//64,::g//64].float()
        y=field[:,sites[:,0],sites[:,1]]+noise[t]
        if reader is None:
            p=field.flatten(1)@readout
            mon=p
        else:
            z,p=reader.update(t,y,torch.ones_like(y),previous)
            mon=torch.cat((z,p,reader.memory[0]),-1)
        bad=~torch.isfinite(mon).all(-1)|~torch.isfinite(y).all(-1)
        latent=(mon.abs()>100).any(-1)|bad
        u=-.25*p.clamp(-1.2,1.2)
        act=torch.where(bad[:,None],0.,u).double()
        f=force[t].repeat(t+2,1,1)
        f[-n:] += s.linear_combination(act,maps,g)
        base=torch.cat([free,free[-1:]]).flatten(0,1)
        branches=margin.advance(op,base,f,spec["substeps"]).view(t+2,n,g,-1)
        e=op.energy(branches)[0]
        alt=e[-1]+.01*act.square().mean(-1)
        failed=bad|~torch.isfinite(e[-2]+alt)
        take=v.accept(alt,e[-2],~failed)
        if policy!="veto":
            take=torch.full_like(take,policy=="raw")
        current=v.pair(take,branches[-1],branches[-2])
        free=torch.cat((branches[:-1],current[None]))
        paired[t,:t+1]=pair_terms(op,free,force[t])
        command=torch.where(take[:,None],act,0.)
        previous=command.float()
        fee=.01*command.square().mean(-1)
        energy=op.energy(current)[0]
        alarm=(torch.maximum(energy,e[0])>100*initial.clamp_min(1.))|latent|failed
        log.append(dict(sensor=y,proposal=u,executed=command,fee=fee,energy=energy,zero=e[0],
                        untreated_local=e[-2],proposed=alt,take=take,bad=failed,alarm=alarm,
                        latent=latent,physical=(energy>100*initial.clamp_min(1.)),
                        baseline_alarm=(e[0]>100*initial.clamp_min(1.))))
        if (t+1)%10==0 or t+1==h:
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            print("step",t+1,"seconds",round(time.monotonic()-start,3),flush=True)
    result={k:torch.stack([r[k] for r in log]).cpu() for k in log[0]}
    result.update(paired=paired.cpu(),initial=initial.cpu(),policy=policy)
    meta=dict(source=proof,weights={k:q["state_id"] for k,q in ids.items()},
              input_hash=ident(hashes(dict(force=drive,sites=sites,noise=noise))),metrics=METRICS,
              period_steps=n*h*(h+3)//2,solver=spec)
    return result,dict(**meta,**check(result))
