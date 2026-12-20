"""Real closed-loop reruns with matched observations, timing and commands.

All families carry their own executed history. Every planning method is run
in receding horizon. The only true-field states read in the optimizer belong
to separately named privileged arms. The uncontrolled reference is recorded
only by the scorer.
"""
import time
from pathlib import Path
import math

import numpy as np
import torch
from pde_wm import wave10_risk_panels as panel, wave10_risk_heads as heads
from pde_wm.wave10_risk_predict import select_action
from pde_wm.wave10_risk_planning import LQPlan
from pde_wm.wave10_risk_io import ROOT, read
from pde_wm.wave10.common import sha

MODELS = ROOT/"estimators/h126"
WINDOWS = (1,2,4,8,16)
TASKS = ("turb","jets")
PROPOSALS = ("contrast","direct")
SCALES = ("quarter","half","threequarter","raw")
GATES = ("bare","gate","constant","short","temporal","temporal_gate","penalty","true_short","true_gate")
MATCH = ("matched","threshold","random")
BASELINE = ("state","fir")
FIELD_CONTINUOUS = ("fieldjoint","fieldpulse")


def plans():
    return (["raw"]+[f"menu_{term}_{m}" for m in WINDOWS for term in ("zero","riccati","value")]+
            [f"{mode}_zero_{m}" for m in WINDOWS for mode in ("pulse","joint") if m>1 or mode=="joint"]+
            [f"{mode}_riccati_4" for mode in ("pulse","joint")]+
            [f"field_{term}_{m}" for m in (1,4,16) for term in ("zero","riccati","value")]+
            ["fieldjoint_zero_4"])


def config(group):
    """All development assignments. Matching is estimated on 'tune' only."""
    default = dict(stage="control", horizon=500, n=64, scheme="low", fit=0, variant="base",
                   steps=8, models=str(MODELS))
    def one(role,j,env,name,arms,**changes):
        seed=390187009+5003*role+239*j+1000003*(env=="jets")
        options=dict(default,fit=j,env=env,initial=seed,noise=seed+20000023,
                     random=seed+31000007,proposal=name,arms=list(arms))
        options.update(changes)
        return options
    if group=="planningtrial":
        return [one(0,0,e,"contrast",plans(),n=16,horizon=20) for e in TASKS]
    if group=="planning":
        return [one(1,i,e,"contrast",plans()) for i in range(3) for e in TASKS]
    if group=="references":
        return [one(1,i,e,a,["raw"]) for i in range(3) for e in TASKS for a in BASELINE]
    if group=="gatetrial":
        return [one(2,0,e,a,(*SCALES,*GATES),n=16,horizon=20) for e in TASKS for a in PROPOSALS]
    if group=="tune":
        return [one(3,i,e,a,["gate"]) for i in range(3) for e in TASKS for a in PROPOSALS]
    if group=="gates":
        # C raw is also in planning. Use the same starts and import the identical raw comparison.
        return [one(1,i,e,a,(*[x for x in SCALES if x!="raw" or a=="direct"],*GATES,*MATCH))
                for i in range(3) for e in TASKS for a in PROPOSALS]
    raise ValueError(group)


def raw_choice(score, menu):
    """First strict minimum on the zero-first menu, no tie advantage over zero."""
    valid = torch.isfinite(score).all(-1)
    chosen = torch.where(valid,score.argmin(-1),0)
    action = menu.gather(-2,chosen[...,None,None].expand(*chosen.shape,1,menu.shape[-1])).squeeze(-2)
    return action,chosen,valid


def plan_choice(name, plan, z, field, menu, remaining, steps, terminal):
    mode, tail, window = name.split("_")
    m = int(window)
    x = field if mode in ("field",*FIELD_CONTINUOUS) else z
    if mode in ("field","menu"):
        score = plan.score(x,menu,remaining,m,terminal if tail=="value" else tail)
        act,index,ok = raw_choice(score,menu)
        return act,index,ok,score[:,0]-score.amin(-1),None
    assert mode in ("joint","pulse",*FIELD_CONTINUOUS)
    sol = plan.joint(x,remaining,m,tail,steps=steps,pulse=mode in ("pulse","fieldpulse"))
    return sol.actions[:,0],None,sol.valid,sol.initial-sol.cost,sol


def choose_gate(name, x, u, left, models, rule, physical=None):
    """The true_gate and true_short comparators pay separate forward calls."""
    score = None
    if name in ("bare","gate","constant","penalty"):
        score = models["ridge"](x,u)
    elif name in ("temporal","temporal_gate"):
        score = models["temporal"](x,u)
    elif name=="short":
        score = models["short"](x,u)
    elif name=="true_gate":
        score = physical+models["tail"](x,u)
    elif name=="true_short":
        score = physical
    else:
        raise ValueError(name)
    margin = 0.
    if name in ("gate","temporal_gate","true_gate"):
        which = dict(gate="ridge",temporal_gate="temporal",true_gate="tail")[name]
        margin = rule[which+"_size"]*heads.size(u,left)
    if name=="constant":
        margin = rule["ridge_constant"]
    if name=="penalty":
        # Tenfold extra effort fee in the score, not in the actual plant cost.
        margin = .1*u.square().mean(-1)
    idx,valid = select_action(score,margin,return_valid=True)
    upper = score+margin
    upper[...,0] = 0.
    return u.gather(-2,idx[:,None,None].expand(-1,1,8))[:,0],idx,valid,upper


class Timings:
    """Device intervals; solver cost is separate from model/selection time."""
    def __init__(self,device):
        self.gpu = torch.device(device).type=="cuda"
        self.times = {}

    def mark(self):
        if self.gpu:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            return e
        return time.perf_counter()

    def done(self,tag,event):
        self.times.setdefault(tag,[]).append((event,self.mark()))

    def report(self):
        if self.gpu:
            torch.cuda.synchronize()
        return {k:torch.tensor([(a.elapsed_time(b) if self.gpu else 1000*(b-a)) for a,b in pairs],
                              dtype=torch.float64) for k,pairs in self.times.items()}


@torch.no_grad()
def execute(c,device="cuda"):
    p = panel.Panel(c, device)
    names = c["arms"]
    b,n,h = len(names),p.n,p.h
    assert b>0 and len(set(names))==b
    tag = p.env+"_"+c["proposal"]
    gate = any(k in GATES for k in names)
    fitted = any(k not in (*GATES,*MATCH,*SCALES) for k in names)
    info = dict(**p.info, arms=names, estimates={}, extra_true=[], optimizer={})
    timings = Timings(device)
    if gate or any("_value_" in a for a in names):
        models, rule, evidence = heads.restore(Path(c["models"]),tag,device,gate)
        info["estimates"] = evidence
    else:
        models, rule = {}, {}
    if fitted:
        assert c["proposal"] in ("contrast","state")
        plan = LQPlan.from_anchor(p.anchor,p.env,h,device)
        direction = p.basis.double().T @ p.readout.double()
        info["optimizer"] = plan.diagnostics
        def terminal(z,left):
            return left*models["value"](heads.terminal_x(z,direction,left))
    if set(names).intersection(MATCH):
        path = Path(c["models"])/"match.json"
        match = read(path)[tag]
        info["matching"] = dict(sha=sha(path),**match)
        rng = torch.Generator().manual_seed(c["random"])
        random = torch.rand((h,n),generator=rng,dtype=torch.float64).to(device)
    truth = [i for i,a in enumerate(names) if a in ("true_short","true_gate")]
    info["extra_true"] = [names[i] for i in truth]
    # Only the continuous true-field arms bypass the reader. A field menu
    # still requires the reader's proposal, even though its score uses the field.
    bypass = torch.tensor([name.split("_",1)[0] in FIELD_CONTINUOUS for name in names],
                          device=device,dtype=torch.bool)[:,None]
    reader = p.readers[c["proposal"]]
    previous = torch.zeros(b*n,8,device=device)
    controlled = p.init.repeat(b,1,1)
    reference = p.init
    threshold = 100*p.initial.clamp_min(1.)
    logs,history = [],[]
    tic = time.monotonic()
    for t in range(h):
        left = h-t
        ev = timings.mark()
        field = p.op.physical(controlled)[:,::p.g//64,::p.g//64].float()
        y = field[:,p.sites[:,0],p.sites[:,1]]+p.noise[t].repeat(b,1)
        z,d = reader.update(t,y,torch.ones_like(y),previous)
        monitor = torch.cat((z,d,reader.memory[0]),-1)
        bad = ~torch.isfinite(monitor).all(-1)|~torch.isfinite(y).all(-1)
        lat = bad|(monitor.abs()>100).any(-1)
        proposal = torch.where(bad[:,None],0.,-.25*d.clamp(-1.2,1.2)).double().view(b,n,8)
        menu = proposal[:,:,None]*p.scales[:,None]
        if gate:
            x = heads.canonical(panel.features(y,previous,z,d,t,h,history),y.shape[-1]).view(b,n,-1)
        if fitted:
            z = z.view(b,n,-1)
        timings.done("observe",ev)
        local = {}
        if truth:
            # The one-step privileged comparison uses the actual next drive on its own history.
            ev = timings.mark()
            start = controlled.view(b,n,p.g,-1)[truth].repeat_interleave(5,dim=0).flatten(0,1)
            force = p.force[t].repeat(5*len(truth),1,1)
            force = force+p.force_action(menu[truth].transpose(1,2))
            post = p.advance(start,force)
            costs = p.op.energy(post)[0].view(len(truth),5,n).transpose(1,2)
            costs = costs+.01*menu[truth].square().mean(-1)
            local = dict(zip(truth,costs-costs[:,:,:1]))
            timings.done("privileged_simulations",ev)
        chosen = []
        record = {}
        for j,name in enumerate(names):
            ev = timings.mark()
            u = menu[j]
            ok = torch.ones(n,dtype=torch.bool,device=device)
            field_bad = torch.zeros_like(ok)
            na = u.new_full((n,),float("nan"))
            idx = torch.full((n,),-1,dtype=torch.long,device=device)
            gain = residual = gap = na
            first = torch.full_like(idx,-1)
            bound = u.new_full((n,5),float("nan"))
            if name in SCALES:
                code = SCALES.index(name)+1
                act = u[:,code]
                idx.fill_(code)
            elif name in MATCH:
                rate = match["rate"]
                if name=="random":
                    ratio = (random[t]<rate).double()
                elif name=="matched":
                    ratio = u.new_full((n,),match["scale"])
                else:
                    ratio = (proposal[j].square().mean(-1)>match["threshold"]).double()
                act = proposal[j]*ratio[:,None]
            elif name in GATES:
                act,idx,ok,bound = choose_gate(name,x[j],u,left,models,rule,local.get(j))
                gain = -bound.gather(-1,idx[:,None])[:,0]
            else:
                projected = None
                if name.startswith("field"):
                    current = field.view(b,n,64,64)[j].flatten(1)
                    projected = current@p.basis/len(p.basis)
                    field_bad = ~torch.isfinite(current).all(-1)|~torch.isfinite(projected).all(-1)
                act,index,ok,gain,sol = plan_choice(name,plan,z[j],projected,u,left,c["steps"],terminal)
                if index is not None:
                    idx = index
                if sol is not None:
                    residual,gap,first = sol.residual,sol.gap,sol.first_bad
            ok = ok & torch.isfinite(act).all(-1) & (act.abs()<=.30000002).all(-1)
            chosen.append(torch.where((ok & ~field_bad)[:,None],act,0.))
            for k,v in dict(code=idx, predicted_gain=gain, gap=gap, residual=residual, bounds=bound,
                            bad_iter=first, solve_bad=~ok, field_bad=field_bad).items():
                record.setdefault(k,[]).append(v)
            timings.done(name,ev)
        ev = timings.mark()
        action = torch.stack(chosen)
        previous = action.flatten(0,1).float()
        f = p.force[t].repeat(b+1,1,1)
        f[n:] += p.force_action(action)
        next_fields = p.advance(torch.cat((reference,controlled)),f)
        reference,controlled = next_fields[:n],next_fields[n:]
        charge = p.op.energy(next_fields)[0].view(b+1,n)
        zero,physical = charge[0],charge[1:]
        fee = .01*action.square().mean(-1)
        record = {k:torch.stack(vs) for k,vs in record.items()}
        reader_bad,reader_latent = bad.view(b,n),lat.view(b,n)
        bad = (reader_bad & ~bypass)|record["field_bad"]|record["solve_bad"]|~torch.isfinite(physical+fee)
        logs.append(dict(**record, cost=physical+fee, energy=physical, zero=zero, fee=fee, action=action,
                         y=y.view(b,n,-1), proposal=proposal, latent=reader_latent & ~bypass,
                         bypass_bad=reader_bad & bypass, bypass_latent=reader_latent & bypass,
                         physical=(physical>threshold)|~torch.isfinite(physical),
                         reference=(zero>threshold)|~torch.isfinite(zero), bad=bad))
        timings.done("advance",ev)
        if (t+1)%10==0 or t+1==h:
            if timings.gpu:
                torch.cuda.synchronize()
            print("step", t+1,"seconds",round(time.monotonic()-tic,3),flush=True)
    raw = {k:torch.stack([r[k] for r in logs]).cpu() for k in logs[0]}
    raw.update(initial=p.initial.cpu(),elapsed=timings.report())
    elapsed = time.monotonic()-tic
    info.update(loop_seconds=elapsed, period_steps=h*n*(b+1+5*len(truth)), results=audit(c,raw))
    return raw, info


def first_time(flag):
    t = torch.arange(1,len(flag)+1)[:,None]
    return torch.where(flag,t,len(flag)+1).amin(0)


def audit(c,r):
    h,b,n = c["horizon"],len(c["arms"]),c["n"]
    assert r["cost"].shape==(h,b,n) and r["zero"].shape==(h,n)
    assert r["action"].shape==(h,b,n,8) and (r["action"].abs()<=.30000002).all()
    assert torch.allclose(r["fee"], .01*r["action"].square().mean(-1))
    assert torch.allclose(r["cost"], r["energy"]+r["fee"], equal_nan=True)
    torch.testing.assert_close(r["y"][0], r["y"][0,:1].expand_as(r["y"][0]), equal_nan=True, rtol=0., atol=0.)
    assert torch.equal(r["physical"],(r["energy"]>100*r["initial"].clamp_min(1))|~torch.isfinite(r["energy"]))
    assert torch.equal(r["reference"],(r["zero"]>100*r["initial"].clamp_min(1))|~torch.isfinite(r["zero"]))
    # Old development receipts and other stages predate the side diagnostics.
    if any(k in r for k in ("bypass_bad","bypass_latent","field_bad")):
        for k in ("bypass_bad","bypass_latent","field_bad"):
            assert r[k].dtype == torch.bool and r[k].shape == (h,b,n)
        pure = torch.tensor([a.split("_",1)[0] in FIELD_CONTINUOUS for a in c["arms"]])
        uses_field = torch.tensor([a.startswith("field") for a in c["arms"]])
        assert not r["field_bad"][:,~uses_field].any()
        assert not (r["field_bad"] & ~r["bad"]).any()
        assert not r["bypass_latent"][:,~pure].any()
        assert not (r["bypass_bad"] & ~r["bypass_latent"]).any()
        assert not r["latent"][:,pure].any()
        actual = r["field_bad"]|r["solve_bad"]|~torch.isfinite(r["cost"])
        assert torch.equal(r["bad"][:,pure],actual[:,pure])
    out = {}
    zero = r["zero"].sum(0)
    for j,name in enumerate(c["arms"]):
        a = r["action"][:,j]
        failed = r["bad"][:,j]
        act = a.abs().amax(-1)>0
        if name in SCALES:
            code = SCALES.index(name)+1
            assert torch.allclose(a[~failed],r["proposal"][:,j][~failed]*(code/4))
        elif name in GATES or name.startswith(("field_","menu_")):
            code = r["code"][:,j]
            assert (code>=0).all() and (code<=4).all()
            assert torch.allclose(a[~failed],(r["proposal"][:,j]*(code[...,None]/4))[~failed])
            if name in GATES:
                u = r["bounds"][:,j]
                assert not u[...,0].any()
                assert torch.equal(u.argmin(-1)[~failed],code[~failed])
        cost = r["cost"][:,j].sum(0)
        bad = failed.any(0)|~torch.isfinite(cost)
        ref_bad = ~torch.isfinite(zero)|(zero<=0)
        valid = ~(bad|ref_bad)
        finite = bool(valid.all())
        val = 100*(zero-cost)/zero
        earliest = {k:int(first_time(r[k] if k=="reference" else r[k][:,j]).min())
                    for k in ("bad","latent","physical","reference","solve_bad")}
        out[name] = dict(gain=float(val.mean()) if finite else None,
                         adverse=int(((cost>zero)&valid).sum()),invalid=int((~valid).sum()),
                         invalid_cost=int(bad.sum()),invalid_zero=int(ref_bad.sum()),
                         alarm=int((r["physical"][:,j]|r["latent"][:,j]|r["reference"]).any(0).sum()),
                         first={k:(None if t>h else t) for k,t in earliest.items()},
                         nonzero=int(act.sum()), rms=float(a.square().mean().sqrt()),
                         mean_ms_per_batch=float(r["elapsed"][name].mean()))
    return out


def match(root,revision):
    """Fix simple matched gates on held-aside development paths only."""
    from pde_wm.wave10_risk_io import entries, records
    jobs = entries(ROOT/"v3/tune",revision)
    rules = {}
    for env in TASKS:
        for source in PROPOSALS:
            arms = [(records(p),chain[-1]["records"]) for c,p,chain in jobs if
                    c["env"]==env and c["proposal"]==source and c["arms"]==["gate"]]
            assert len(arms)==3 and not any(r["bad"].any() for r,_ in arms)
            u = torch.stack([r["action"] for r,_ in arms])
            p = torch.stack([r["proposal"] for r,_ in arms])
            power = p.square().mean(-1)
            rate = float((u.abs().amax(-1)>0).double().mean())
            scale = float((u.square().sum()/p.square().sum()).sqrt()) if p.square().sum()>0 else 0.
            threshold = float(torch.quantile(power,1-rate))
            rules[env+"_"+source] = dict(rate=rate,threshold=threshold,scale=scale,
                                        inputs=[v for _,v in arms])
    from scripts.run_wave10_risk import save
    path = Path(root)/"match.json"
    assert not path.exists()
    save(path,rules)
    print(rules)
