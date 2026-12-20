"""Matched direction substitutions using only old v3 inputs. All selectors have two-step preview."""
import time

import torch

from pde_wm.wave10.common import hashes
from pde_wm.wave10_risk_control import Timings,raw_choice
from pde_wm import wave10_risk_crossmodel as cross

ARMS=("proposal_min","field_min","field","orient")
MENUS=("proposal",*ARMS)


def config(group):
    assert group in ("dirtrial","direction")
    return [dict(c,stage="direction",arms=list(ARMS))
            for c in cross.config("modeltrial" if group=="dirtrial" else "crossmodel")]


def options(u,v):
    """Return both directions at their smaller feasible Euclidean length, and a sign intervention."""
    a,b=(torch.linalg.vector_norm(x,dim=-1,keepdim=True) for x in (u,v))
    small=torch.minimum(a,b)
    def shrink(d,n):
        return d*(small/torch.where(n==0,1.,n))
    flip=(u*v).sum(-1,keepdim=True)<0.
    return dict(proposal=u,proposal_min=shrink(u,a),field_min=shrink(v,b),
                field=v,orient=torch.where(flip,-u,u))


def menus(p,t,w,u):
    choices=u[...,None,:]*p.scales[:,None]
    scores=cross.score("preview_full",None,None,p.op,p.force_action,p.advance,w,None,choices,
                       p.h-t,p.force[t:t+2])
    return scores,raw_choice(scores,choices)


@torch.no_grad()
def execute(c,device="cuda"):
    assert c in config("dirtrial")+config("direction")
    p=cross.panel.Panel(c,device)
    b,n,h=len(ARMS),p.n,p.h
    ref=p.init
    state=ref.repeat(b,1,1)
    reader=p.readers["contrast"]
    previous=torch.zeros(b*n,8,device=device)
    uses_reader=torch.tensor([name!="field" for name in ARMS],device=device)[:,None]
    timings=Timings(device)
    threshold=100*p.initial.clamp_min(1.)
    rows,probe=[],[]
    begin=time.perf_counter()
    for t in range(h):
        tick=timings.mark()
        field=p.op.physical(state).float()
        y=field[:,p.sites[:,0],p.sites[:,1]]+p.noise[t].repeat(b,1)
        z,d=reader.update(t,y,torch.ones_like(y),previous)
        mon=torch.cat([y,z,d,reader.memory[0]],-1).unflatten(0,(b,n))
        read_bad=~torch.isfinite(mon).all(-1)
        target=(field.flatten(1)@p.readout).view(b,n,8)
        field_bad=~torch.isfinite(target).all(-1)
        proposal=torch.where(read_bad[...,None],0.,-.25*d.view(b,n,8).clamp(-1.2,1.2)).double()
        truth=torch.where(field_bad[...,None],0.,-.25*target.clamp(-1.2,1.2)).double()
        opts=options(proposal,truth)
        actual=torch.stack([opts[k][i] for i,k in enumerate(ARMS)])
        w=state.unflatten(0,(b,n))
        timings.done("observe",tick)
        paid,code,scores,valid=[],[],[],[]
        for j,name in enumerate(ARMS):
            tick=timings.mark()
            score,(a,k,ok)=menus(p,t,w[j],actual[j])
            paid.append(a)
            code.append(k)
            scores.append(score)
            valid.append(ok)
            timings.done(name,tick)
        # Counterfactual choices at exactly the same observed state stay outside the live loop.
        if t+1 in c["periods"]:
            probe.append(torch.stack([menus(p,t,w[0],opts[k][0])[0] for k in MENUS]))
        tick=timings.mark()
        command=torch.stack(paid)
        previous=command.flatten(0,1).float()
        force=p.force[t].repeat(b+1,1,1)
        force[n:]+=p.force_action(command)
        new=p.advance(torch.cat((ref,state)),force)
        ref,state=new[:n],new[n:]
        energy=p.op.energy(new)[0].view(b+1,n)
        base,post=energy[0],energy[1:]
        fee=.01*command.square().mean(-1)
        bad=field_bad|(uses_reader&read_bad)|~torch.stack(valid)|~torch.isfinite(post+fee)
        latent=uses_reader&(read_bad|(mon.abs()>100).any(-1))
        rows.append(dict(cost=post+fee,energy=post,zero=base,fee=fee,code=torch.stack(code),action=command,
                         physical=(post>threshold)|~torch.isfinite(post),reference=(base>threshold)|~torch.isfinite(base),
                         bad=bad,latent=latent,proposal=proposal,truth=truth,origin=actual,scores=torch.stack(scores),
                         read_bad=read_bad,field_bad=field_bad,field_alarm=(target.abs()>100).any(-1)|field_bad,
                         y=y.view(b,n,-1)))
        timings.done("advance",tick)
        if (t+1)%25==0 or t+1==h:
            if torch.device(device).type=="cuda":
                torch.cuda.synchronize()
            print("period",t+1,"elapsed",round(time.perf_counter()-begin,3),flush=True)
    data={k:torch.stack([r[k] for r in rows]).cpu() for k in rows[0]}
    data.update(initial=p.initial.cpu(),timings=timings.report(),probe=torch.stack(probe).cpu())
    paid=(b+1)*n*h
    simulations=b*5*n*(2*h-1)
    counterfactual=len(MENUS)*5*n*sum(min(h-d+1,2) for d in c["periods"])
    return data,dict(**p.info,arms=list(ARMS),period_steps=paid+simulations+counterfactual,
                     elapsed=time.perf_counter()-begin,paid=paid,forecast=simulations,probes=counterfactual,
                     check=audit(c,data),stored=hashes({k:v for k,v in data.items() if k!="timings"}))


def audit(c,r):
    h,n,b=c["horizon"],c["n"],len(ARMS)
    assert c["role"]=="development" and c["arms"]==list(ARMS) and c["window"]==2
    assert r["scores"].shape==(h,b,n,5) and r["probe"].shape==(len(c["periods"]),5,n,5)
    assert all(v.shape==(h,) and torch.isfinite(v).all() and v.min()>=0 for v in r["timings"].values())
    assert set(r["timings"])==set(ARMS)|{"observe","advance"}
    u,v=r["proposal"],r["truth"]
    z=options(u,v)
    selected=torch.stack([z[name][:,j] for j,name in enumerate(ARMS)],1)
    torch.testing.assert_close(r["origin"],selected,rtol=1.e-13,atol=1.e-14)
    assert selected.abs().max()<=.30000002
    torch.testing.assert_close(z["proposal_min"].norm(dim=-1),z["field_min"].norm(dim=-1))
    torch.testing.assert_close(z["orient"].abs(),u.abs())
    assert ((z["orient"]*v).sum(-1)>=-1.e-12).all()
    for field in ("proposal","truth","y"):
        start=r[field][0]
        torch.testing.assert_close(start,start[:1].expand_as(start),atol=1.e-6,rtol=1.e-6)
    q=r["scores"]
    ok=torch.isfinite(q).all(-1)
    k=torch.where(ok,q.argmin(-1),0)
    assert torch.equal(k,r["code"])
    torch.testing.assert_close(r["action"],selected*k[...,None]/4)
    torch.testing.assert_close(r["fee"],.01*r["action"].square().mean(-1))
    torch.testing.assert_close(r["cost"],r["energy"]+r["fee"],equal_nan=True)
    reader=torch.tensor([name!="field" for name in ARMS])[:,None]
    assert torch.equal(r["bad"],(reader&r["read_bad"])|r["field_bad"]|~ok|~torch.isfinite(r["cost"]))
    for key,val in (("physical",r["energy"]),("reference",r["zero"])):
        assert torch.equal(r[key],(val>100*r["initial"].clamp_min(1.))|~torch.isfinite(val))
    for j,v in enumerate(c["periods"]):
        torch.testing.assert_close(r["probe"][j,1],q[v-1,0],equal_nan=True)
    torch.testing.assert_close(r["probe"][0,1:],q[0],rtol=2.e-6,atol=2.e-6,equal_nan=True)
    torch.testing.assert_close(r["probe"][...,0],r["probe"][:,:1,:,0].expand_as(r["probe"][...,0]),
                               atol=2.e-10,rtol=2.e-10,equal_nan=True)
    paid=q[-1].gather(-1,k[-1,...,None])[...,0]
    mask=~r["bad"][-1]
    torch.testing.assert_close(paid[mask],r["cost"][-1][mask],atol=2.e-9,rtol=2.e-9)
    return dict(decisions=k.numel(),bad=int(r["bad"].sum()),invalid_score=int((~ok).sum()),
                invalid_probe=int((~torch.isfinite(r["probe"]).all(-1)).sum()))
