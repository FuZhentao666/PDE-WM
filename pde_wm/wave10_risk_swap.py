"""Replay fixed development commands on actuator supports with a common physical clock."""
from __future__ import annotations
import time
import math
import torch
from pde_wm import wave10_risk_transfer as tr
from pde_wm.wave10_risk_io import ROOT,read,digest,records,entries

LABEL="command_replay_development"
PIN="338d339d569cbe7f95cc035f4e1797de83f81649"
GROUP="geo13"
S=tr.S
# The first four keep the original Gram. Halfpower is a separate low-pass intervention.
FULL=("base","single","mixed","opposite")
RECEIVERS=FULL+("halfpower",)
RULES=("contrast","fir")


def roster(name,parent):
    assert name in ("probe","exchange") and parent==PIN
    root=ROOT/GROUP/"paired"
    seen=set()
    plan=[]
    for c,f,chain in entries(root,PIN):
        env,i,d,v=c["env"],c["fit"],c["start"],c["variant"]
        if v=="layout":
            continue
        assert c["horizon"]==500 and c["n"]==16 and c["role"]=="geometry_development"
        assert tuple(c["arms"])==tr.arms(v)
        key=(env,i,d,v)
        assert key not in seen
        seen.add(key)
        if name=="probe" and (i or d!=16):
            continue
        last=chain[-1]
        assert last["parent_exit"]["code"]==0 and last["parent_exit"]["pid"]==last["pid"]
        link=dict(job=f.parent.name,attempt=f.name,revision=PIN,config=digest(c),summary=last["summary"],
                  records=last["records"])
        plan.append(dict(backend="cpu",stage=name,role=LABEL,env=env,fit=i,start=d,variant=v,
                    initial=c["initial"],noise=c["noise"],n=16,horizon=20 if name=="probe" else 500,
                    precision="complex128 recorded float64 commands",source=link,receivers=list(RECEIVERS)))
    assert seen=={(e,i,d,v) for e in ("turb","jets") for i in range(3) for d in range(0,64,16)
                  for v in tr.TYPES}
    assert len(plan)==(6 if name=="probe" else 72)
    return plan


def supports(jets,period):
    single=tr.modes.replacement(jets,period,"single")[0]
    mixed=tr.modes.replacement(jets,period,"mixed")[0]
    low=single/math.sqrt(2.)
    sources=(jets,single,mixed,2.*low-mixed,low)
    fields=torch.stack([torch.fft.irfft2(S.embed(x,64),norm="forward").flatten(1) for x in sources])
    gram=fields@fields.transpose(-1,-2)/4096.
    goal=gram[0].expand_as(gram).clone()
    goal[-1]*=.5
    err=(gram-goal).abs().max()
    assert torch.isfinite(err) and float(err)<1.e-11
    assert float(((fields[2]-fields[4])@fields[1].T/4096.).abs().max())<1.e-11
    maps=torch.stack([S.spatial_map(x,64,"cpu") for x in sources])
    return maps,gram,float(err)


def load(c):
    q=c["source"]
    root=ROOT/GROUP/"paired"
    path=root/q["job"]/q["attempt"]
    assert q["revision"]==PIN and path.resolve().parent.parent==root.resolve()
    info=read(path/"summary.json")
    cfg=read(path.parent/"config.json")
    assert digest(cfg)==q["config"] and cfg==info["config"]
    assert all(c[k]==cfg[k] for k in ("env","fit","initial","noise","variant","n","start"))
    for k,ext in (("summary","json"),("records","pt")):
        assert tr.common.sha(path/f"{k}.{ext}")==q[k]
    x=records(path)
    tr.audit(cfg,x)
    source=["frozen" if c["variant"]=="base" else "trained","fir"]
    j=[cfg["arms"].index(k) for k in source]
    h=c["horizon"]
    assert x["accepted"][:h,j].all() and not x["bad"][:h,j].any()
    cmd=x["executed"][:h,j].contiguous()
    assert cmd.dtype==torch.float64 and cmd.shape==(h,2,16,8)
    return cfg,info,cmd,x["cost"][:h,j],x["zero"][:h]


def command_error(cmd,gram):
    power=torch.einsum("...i,aij,...j->a...",cmd,gram,cmd)
    goal=power[0].expand_as(power).clone()
    goal[-1]*=.5
    err=float((power-goal).abs().max())
    assert err<1.e-11
    return err


def replay(op,u,force,maps,cmd,steps):
    # Receiver fields never return to the controller that produced these commands.
    h,r,n,_=cmd.shape
    m=len(maps)
    assert force.shape==(h,n,64,33)
    w=u.repeat(m*r,1,1)
    threshold=op.energy(u)[0].clamp_min(1.)*100.
    energy=[]
    tic=time.monotonic()
    for t in range(h):
        forcing=torch.view_as_complex((cmd[t].reshape(r*n,8)@maps).view(m,r,n,64,33,2))
        w=tr.advance(op,w,(forcing+force[t]).view(-1,64,33),steps)
        energy.append(op.energy(w)[0].view(m,r,n))
        if (t+1)%50==0 or t+1==h:
            print("period",t+1,"time",round(time.monotonic()-tic,3),flush=True)
    e=torch.stack(energy)
    fee=.01*cmd.square().mean(-1)
    paid=e+fee[:,None]
    return dict(energy=e,cost=paid,bad=~torch.isfinite(paid),physical=~torch.isfinite(e)|(e>threshold),
                fee=fee,executed=cmd)


@torch.no_grad()
def execute(c,target):
    tic=time.monotonic()
    assert c["role"]==LABEL and tuple(c["receivers"])==RECEIVERS
    cfg,info,cmd,diagonal,zero=load(c)
    matched,meta=tr.fetch(cfg["matched"],"models")
    assert meta["hashes"]=={n:tr.common.hashes(t) for n,t in matched.items()}
    op,u,force,original,sites,eps,proof=tr.physical_inputs(cfg,matched["header"])
    assert digest(proof)==digest({k:info[k] for k in proof})
    ref=cfg["variant"]
    spec=proof["solver"]
    bank,_=tr.V.inputs(c["env"],c["initial"],c["noise"],64,500)
    maps,gram,gap=supports(bank["jets"],spec["period"])
    idx=FULL.index(ref)
    assert torch.equal(original,maps[idx])
    power=command_error(cmd,gram)
    x=replay(op,u,force[:c["horizon"]],maps,cmd,spec["substeps"])
    check=(diagonal-x["cost"][:,idx]).abs()
    x.update(zero=zero,observed=diagonal,gram=gram)
    valid=torch.isfinite(check)
    report=dict(config=c,reference=proof,training=info["training"],rules=list(RULES),
                maps=tr.common.hashes(dict(maps=maps)),gram_error=gap,power_error=power,
                diagonal_max=float(check[valid].max()) if valid.any() else None,
                different=int((check!=0).sum()),invalid=int((~valid).sum()),
                results=tr.common.hashes(x),seconds=time.monotonic()-tic)
    return x,report
