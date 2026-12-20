"""Reconstruct checked C histories for a terminal cost audit. Historical development only."""
import time
import torch

from pde_wm import wave10_risk_panels as panel
from pde_wm.wave10 import common

V = panel.v
ROLE = "tail_development"


def roster(name, parent=None):
    if name in ("warm", "reach"):
        trial = name=="warm"
        assert parent is None
        return [dict(q, stage=name, role=ROLE, backend="cpu", periods=[], bank_n=64, bank_horizon=500,
                     n=2 if trial else 16, prefix=20 if trial else 492,
                     precision="complex128 state and float32 observer")
                for q in panel.config("factors") if q["variant"]=="base" and (not trial or q["fit"]==0)]
    if name in ("drytail", "taudit", "guard"):
        from pde_wm import wave10_risk_tail_feedback as evaluation
        return evaluation.roster(name, parent)
    raise ValueError(name)


def age(drive):
    """Duration including the current charged period. Only the observed prefix is accepted."""
    assert drive.ndim==3 and drive.shape[2]==4 and torch.isfinite(drive).all()
    change = drive[1:]!=drive[:-1]
    new = change[...,:2].any(-1)
    assert torch.equal(new, change[...,2:].any(-1))
    times = torch.arange(1,len(drive))[:,None]
    last = (times*new).amax(0)
    assert (last>0).all()
    result = len(drive)-last
    assert ((result>=1)&(result<=14)).all()
    return result


def box(w):
    z = torch.cat([w[:,:22,:22], w[:,-21:,:22]], dim=1).contiguous()
    assert torch.equal(panel.s.embed(z,64),w)
    return z


@torch.no_grad()
def prefix(p, steps, drive, jets):
    n = p.n
    w = zero = p.init
    threshold = 100*p.initial.clamp_min(1.)
    prev = torch.zeros(n,8)
    reader = p.readers["contrast"]
    logs = []
    assert w.shape==(n,64,33) and 14<=steps<=492
    tic = time.perf_counter()
    for t in range(steps):
        y, z, d, action, latent, bad, _ = p.observe(t, w, prev, "contrast")
        forcing = p.force[t].repeat(3,1,1)
        forcing[2*n:] += p.force_action(action)
        zero, base, trial = p.advance(torch.cat([zero,w,w]),forcing).split(n)
        ref = p.op.energy(zero)[0]
        free = p.op.energy(base)[0]
        cost = p.op.energy(trial)[0] + .01*action.square().mean(-1)
        bad |= ~torch.isfinite(cost+free)
        take = V.accept(cost,free,~bad)
        w = V.pair(take,trial,base)
        executed = torch.where(take[:,None],action,0.)
        prev = executed.float()
        energy = p.op.energy(w)[0]
        logs.append(dict(proposed=cost, initial_free=free, cost=energy+.01*executed.square().mean(-1),
                         energy=energy, zero=ref, action=action, executed=executed, accepted=take,
                         bad=bad, latent=latent, physical=~energy.isfinite()|(energy>threshold),
                         reference=~ref.isfinite()|(ref>threshold)))
        if (t+1)%50==0 or t+1==steps:
            print("prefix",t+1,"seconds",round(time.perf_counter()-tic,3),flush=True)
    # Only the audit simulator gets the eight held-out drives and noise vectors.
    data = {k:torch.stack([v[k] for v in logs]) for k in logs[0]}
    known = drive[:steps]
    future = drive[steps:steps+8]
    assert len(future)==8
    src = panel.s.spatial_map(panel.s.forcing_basis(),64,"cpu")
    verify = panel.s.linear_combination(drive.flatten(0,1),src,64).view(len(drive),n,64,33)
    torch.testing.assert_close(verify,p.force,rtol=0.,atol=0.)
    data.update(incoming=box(w), reference_field=box(zero), threshold=threshold, jets=jets,
                previous=prev, history=known, future=future, age=age(known),
                noise=p.noise[steps:steps+8], sensors=p.sites, y=reader.y, mask=reader.mask,
                hidden=reader.memory.squeeze(0))
    return data


def audit(c,x):
    n,steps = c["n"],c["prefix"]
    a, u, take = x["action"],x["executed"],x["accepted"]
    assert a.shape==u.shape==(steps,n,8) and take.shape==(steps,n)
    assert torch.equal(take,V.accept(x["proposed"],x["initial_free"],~x["bad"]))
    assert torch.equal(u,torch.where(take[...,None],a,0.)) and (a.abs()<.300001).all()
    assert torch.equal(x["previous"],u[-1].float()) and x["hidden"].shape==(n,128)
    assert x["noise"].shape[:2]==(8,n) and x["future"].shape==(8,n,4)
    assert torch.equal(age(x["history"]),x["age"]) and x["history"].shape==(steps,n,4)
    torch.testing.assert_close(x["cost"],torch.where(take,x["proposed"],x["initial_free"]),equal_nan=True)
    torch.testing.assert_close(x["cost"],x["energy"]+.01*u.square().mean(-1),equal_nan=True)
    for key, label in (("incoming","energy"),("reference_field","zero")):
        q = x[key]
        power = V.squared(q)
        norm = .5*power[:,:,0].sum(1)+power[:,:,1:].sum((1,2))
        torch.testing.assert_close(norm,x[label][-1],rtol=1.e-11,atol=1.e-11,equal_nan=True)
    return dict(periods=steps*n*3, invalid=int((x["bad"]|~x["cost"].isfinite()).any(0).sum()),
                invalid_reference=int((~x["zero"].isfinite()).any(0).sum()),
                alarm=int((x["latent"]|x["physical"]|x["reference"]).any(0).sum()))


def reach(c):
    tic = time.perf_counter()
    assert c in roster(c["stage"]) and c["role"]==ROLE
    p = panel.Panel(c,"cpu")
    bank,proof = panel.input_bank(c)
    assert p.proof==proof
    x = prefix(p,c["prefix"],bank["drive"].transpose(0,1).contiguous(),bank["jets"])
    check = audit(c,x)
    return x, dict(**p.info, config=c, check=check, results=common.hashes(x), elapsed=time.perf_counter()-tic)


def execute(c,target):
    if c["stage"] in ("warm","reach"):
        return reach(c)
    if c["stage"] in ("drytail", "taudit", "guard"):
        from pde_wm import wave10_risk_tail_feedback as evaluation
        return evaluation.execute(c, target)
    raise ValueError(c["stage"])
