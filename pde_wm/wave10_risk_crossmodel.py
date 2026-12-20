"""Development only. Match one decision menu across information and propagation models."""
from __future__ import annotations

import time
import torch
from pde_wm import wave10_risk_panels as panel
from pde_wm.wave10_risk_control import Timings,raw_choice,config as controls
from pde_wm.wave10_risk_planning import LQPlan
from pde_wm.wave10.common import hashes

# Model, input state, future forcing, scoring space. All arms share the same C proposer.
ARMS={
    "affine_est":("linear","estimate","intercept","pod"),
    "affine_proj":("linear","project","intercept","pod"),
    "linear_est":("linear","estimate","none","pod"),
    "linear_proj":("linear","project","none","pod"),
    "pde_est":("solver","estimate","none","pod"),
    "pde_proj":("solver","project","none","pod"),
    "pde_full":("solver","field","none","pod"),
    "energy_full":("solver","field","none","field"),
    "preview_full":("solver","field","known","field"),
}
PROBE=(1,20,50,250,499,500)
SCOPE=("turb","jets")


def config(group):
    assert group in ("modeltrial","crossmodel")
    pilot=group=="modeltrial"
    # Recreate the full development draw before taking a prefix.
    return [dict(stage="crossmodel",env=c["env"],fit=c["fit"],proposal="contrast",variant="base",
                 initial=c["initial"],noise=c["noise"],scheme="low",bank_n=64,bank_horizon=500,
                 n=4 if pilot else 16,horizon=20 if pilot else 500,periods=[t for t in PROBE if t<=
                 (20 if pilot else 500)],window=2,arms=list(ARMS),role="development")
            for c in controls("planning") if not pilot or c["fit"]==0]


def project(field,basis):
    return field.flatten(-2).to(basis.dtype)@basis/len(basis)


def lift(z,basis,mask):
    g=mask.shape[0]
    physical=(z.double()@basis.double().T).unflatten(-1,(g,g))
    return torch.fft.rfft2(physical,norm="forward")*mask


def score(rule,plan,basis,op,actuator,advance,w,z,menu,left,preview=None):
    """No forcing stream in the argument list of any no-preview evaluation."""
    kind,source,forcing,space=ARMS[rule]
    assert (preview is not None)==(forcing=="known") and left>0
    assert (z is not None)==(source=="estimate") and (w is not None)==(source!="estimate")
    length=min(2,left)
    if source=="project":
        z=project(op.physical(w).float(),basis)
    if kind=="linear" and forcing=="intercept":
        return plan.score(z,menu,left,2,"zero")
    result=.01*menu.square().mean(-1)
    if kind=="linear":
        pred=z.double()[:,None]
        for j in range(length):
            pred=pred@plan.A.T
            if not j:
                pred=pred+menu@plan.B.T
            result=result+.5*pred.square().sum(-1)
        return result
    if source!="field":
        w=lift(z,basis,op.keep)
    state=w[:,None].expand(-1,5,-1,-1).flatten(0,1)
    force=actuator(menu).reshape_as(state)
    for j in range(length):
        u=force if not j else torch.zeros_like(force)
        if preview is not None:
            u=u+preview[j].repeat_interleave(5,0)
        state=advance(state,u)
        if space=="pod":
            energy=.5*project(op.physical(state),basis.double()).square().sum(-1)
        else:
            energy=op.energy(state)[0]
        result=result+energy.reshape_as(result)
    return result


def workload(c):
    h,n=c["horizon"],c["n"]
    b=len(ARMS)
    m=sum(r[0]=="solver" for r in ARMS.values())
    common=sum(min(h-t+1,2) for t in c["periods"])
    paid=h*n*(b+1)
    forecast=n*m*5*(2*h-1)
    extra=n*m*5*common
    return dict(period_steps=paid+forecast+extra,paid=paid,prediction=forecast,probe=extra)


@torch.no_grad()
def execute(c,device="cuda"):
    assert c in config("modeltrial")+config("crossmodel")
    p=panel.Panel(c,device)
    n,h,b=p.n,p.h,len(ARMS)
    observer=p.readers["contrast"]
    plan=LQPlan.from_anchor(p.anchor,p.env,h,device)
    state=p.init.repeat(b,1,1)
    base=p.init
    old=torch.zeros(b*n,8,device=device)
    threshold=100*p.initial.clamp_min(1.)
    timings=Timings(device)
    rows,probe=[],[]
    tick=time.perf_counter()
    for t in range(h):
        mark=timings.mark()
        field=p.op.physical(state).float()
        y=field[:,p.sites[:,0],p.sites[:,1]]+p.noise[t].repeat(b,1)
        z,d=observer.update(t,y,torch.ones_like(y),old)
        mon=torch.cat((z,d,observer.memory[0]),-1)
        read_bad=(~torch.isfinite(mon).all(-1)|~torch.isfinite(y).all(-1)).view(b,n)
        latent=read_bad|(mon.abs()>100).any(-1).view(b,n)
        proposal=torch.where(read_bad[...,None],0.,-.25*d.view(b,n,8).clamp(-1.2,1.2)).double()
        menu=proposal[:,:,None]*p.scales[:,None]
        w=state.unflatten(0,(b,n))
        z=z.unflatten(0,(b,n))
        timings.done("observe",mark)

        def select(name,k):
            _,src,fore,_=ARMS[name]
            return score(name,plan,p.basis,p.op,p.force_action,p.advance,
                         w[k] if src!="estimate" else None,z[k] if src=="estimate" else None,
                         menu[k],h-t,p.force[t:t+2] if fore=="known" else None)

        scores,actions,indices,valid=[],[],[],[]
        for j,name in enumerate(ARMS):
            mark=timings.mark()
            matrix=select(name,j)
            a,index,ok=raw_choice(matrix,menu[j])
            actions.append(a)
            scores.append(matrix)
            indices.append(index)
            valid.append(ok)
            timings.done(name,mark)
        # The probe is scored after the live decisions. It never updates a controller.
        if t+1 in c["periods"]:
            probe.append(torch.stack([select(name,0) for name in ARMS]))
        mark=timings.mark()
        action=torch.stack(actions)
        old=action.flatten(0,1).float()
        force=p.force[t].repeat(b+1,1,1)
        force[n:]+=p.force_action(action)
        new=p.advance(torch.cat((base,state)),force)
        base,state=new[:n],new[n:]
        energy=p.op.energy(new)[0].view(b+1,n)
        ref,paid=energy[0],energy[1:]
        fee=.01*action.square().mean(-1)
        invalid=read_bad|~torch.stack(valid)|~torch.isfinite(paid+fee)
        rows.append(dict(cost=paid+fee,energy=paid,zero=ref,fee=fee,physical=(paid>threshold)|~torch.isfinite(paid),
                         reference=(ref>threshold)|~torch.isfinite(ref),latent=latent,bad=invalid,read_bad=read_bad,
                         action=action,code=torch.stack(indices),proposal=proposal,y=y.view(b,n,-1),
                         score=torch.stack(scores)))
        timings.done("advance",mark)
        if (t+1)%20==0 or t+1==h:
            if torch.device(device).type=="cuda":
                torch.cuda.synchronize()
            print("period",t+1,"elapsed",round(time.perf_counter()-tick,3),flush=True)
    data={k:torch.stack([r[k] for r in rows]).cpu() for k in rows[0]}
    data.update(initial=p.initial.cpu(),timings=timings.report(),probe=torch.stack(probe).cpu())
    meta=dict(**p.info,**workload(c),elapsed=time.perf_counter()-tick,arms=list(ARMS),
              protocol=ARMS,check=audit(c,data),stored=hashes({k:v for k,v in data.items() if k!="timings"}))
    return data,meta


def audit(c,data):
    h,n,b=c["horizon"],c["n"],len(ARMS)
    assert c["role"]=="development" and c["arms"]==list(ARMS) and c["window"]==2
    assert c["periods"]==[v for v in PROBE if v<=h]
    scores=data["score"]
    assert scores.shape==(h,b,n,5) and data["probe"].shape==(len(c["periods"]),b,n,5)
    assert all(q.shape==(h,) and torch.isfinite(q).all() and q.min()>=0. for q in data["timings"].values())
    assert set(data["timings"])==set(ARMS)|{"observe","advance"}
    price=.01*data["action"].square().mean(-1)
    assert (data["action"].abs()<=.30000002).all()
    torch.testing.assert_close(price,data["fee"],rtol=0,atol=1.e-12)
    torch.testing.assert_close(data["energy"]+price,data["cost"],equal_nan=True)
    ok=torch.isfinite(scores).all(-1)
    choices=torch.where(ok,scores.argmin(-1),0)
    assert torch.equal(choices,data["code"])
    torch.testing.assert_close(data["action"],data["proposal"]*choices[...,None]/4)
    assert torch.equal(data["bad"],data["read_bad"]|~ok|~torch.isfinite(data["cost"]))
    for name in ("y","proposal"):
        first=data[name][0]
        torch.testing.assert_close(first,first[:1].expand_as(first),atol=1.e-6,rtol=1.e-6)
    torch.testing.assert_close(data["probe"][0],scores[0],atol=2.e-6,rtol=2.e-6,equal_nan=True)
    torch.testing.assert_close(data["probe"][:,0],scores[[t-1 for t in c["periods"]],0],equal_nan=True)
    for key,v in (("physical",data["energy"]),("reference",data["zero"])):
        assert torch.equal(data[key],(v>100*data["initial"].clamp_min(1.))|~torch.isfinite(v))
    # At the last decision a true field/forcing forecast directly predicts the paid charge.
    actual=scores[-1,-1].gather(-1,choices[-1,-1,:,None])[:,0]
    valid=~data["bad"][-1,-1]
    torch.testing.assert_close(actual[valid],data["cost"][-1,-1,valid],rtol=2.e-9,atol=1.e-9)
    return dict(decisions=choices.numel(),bad=int(data["bad"].sum()),invalid_menu=int((~ok).sum()),
                invalid_probe=int((~torch.isfinite(data["probe"]).all(-1)).sum()))
