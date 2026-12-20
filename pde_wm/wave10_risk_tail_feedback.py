"""Terminal work bounds, local screening and separate real feedback branches."""
import time
import numpy as np
import torch

from paper.wave10.review import risk_tailbound as b
from pde_wm import wave10_risk_tail as prior
from pde_wm.wave10 import common, observer
from pde_wm.wave10_risk_io import ROOT, entries, digest, read, records


PREFIX = "d0835ad2601a127ab66ee01729133343098ed204"
RULES = ("local", "hold", "bound", "preview")
G = 2
V = prior.V
cpu = b.cpu
AGE = 8


def roster(name, parent):
    assert name in ("drytail","taudit","guard") and parent==PREFIX
    panel = "warm" if name=="drytail" else "reach"
    src = entries(ROOT/"tail18"/panel,parent)
    assert [c for c,p,v in src]==prior.roster(panel)
    jobs = []
    for c,f,seq in src:
        a = seq[-1]
        assert a["pid"]==a["parent_exit"]["pid"] and a["parent_exit"]["code"]==0
        ref = dict(group=panel, job=f.parent.name, attempt=f.name, revision=parent,
                   records=a["records"], summary=a["summary"], config=digest(c))
        for grid in ("fine","low"):
            for j in range(4 if grid=="fine" else 16):
                pilot = c["fit"]==j==0 and grid=="low"
                if pilot == (name=="guard"):
                    continue
                jobs.append(dict(role=prior.ROLE, backend="cpu", env=c["env"], stage=name, source=ref,
                                 fit=c["fit"], origin=j, scheme=grid, prefix=c["prefix"], horizon=8,
                                 precision="complex128 SciPy flux, float32 observer, float64 RK bounds"))
    assert len(jobs)==(118 if name=="guard" else 2)
    return sorted(jobs,key=lambda c:(c["scheme"]!="fine",c["origin"],c["env"]!="turb",c["fit"]))


def load(c):
    v = c["source"]
    root = ROOT/"tail18"/v["group"]
    assert v["group"]==("warm" if c["stage"]=="drytail" else "reach")
    path = root/v["job"]/v["attempt"]
    assert path.parent.parent==root and path.resolve().is_relative_to(root.resolve())
    receipt = read(path/"status.json")
    assert receipt["git"]==v["revision"]==PREFIX and receipt["state"]=="complete"
    assert receipt["summary"]==v["summary"]==common.sha(path/"summary.json")
    assert receipt["records"]==v["records"]==common.sha(path/"records.pt")
    x, m = records(path), read(path/"summary.json")
    q = m["config"]
    assert digest(q)==receipt["configuration"]==v["config"]
    assert all(q[k]==c[k] for k in ("env","fit","role","prefix")) and c["origin"] in range(q["n"])
    assert common.hashes(x)==m["results"] and prior.audit(q,x)==m["check"]
    return x, m


def stacked(obs):
    return {k:np.stack([x[k] for x in obs]) for k in obs[0]}


def history(net, x, j):
    reader = observer.Causal(net)
    reader.y = x["y"][j:j+1].clone()
    reader.mask = x["mask"][j:j+1].clone()
    reader.memory = x["hidden"][None,j:j+1].clone()
    return reader, x["previous"][j:j+1].clone()


def fork(reader):
    copy = observer.Causal(reader.observer)
    copy.y,copy.mask,copy.memory = reader.y.clone(), reader.mask.clone(), reader.memory.clone()
    return copy


def propose(op, state, reader, prev, yx, eps, t):
    f = op.real(state)
    y = torch.from_numpy(f[::op.n//64,::op.n//64].copy()).float()[yx[:,0],yx[:,1]][None] + eps
    z,d = reader.update(t,y,torch.ones_like(y),prev)
    monitor = torch.cat([z,d,reader.memory[0]],-1)
    bad = bool((~monitor.isfinite()).any()|(~y.isfinite()).any())
    latent = bad or bool((monitor.abs()>100.).any())
    proposal = torch.zeros_like(d) if bad else -.25*d.clamp(-1.2,1.2)
    return proposal[0].double().numpy(),y[0].numpy(),latent,bad


def frozen_forecast(op, spec, state, reader, prev, sites, eps, t, jets, drive, age, remaining, calculate):
    """No late input. Compute three selectors from current information only."""
    start = time.perf_counter()
    u,y,latent,bad = propose(op,state,reader,prev,sites,eps,t)
    decision = time.perf_counter()
    path = b.constant(op, spec["substeps"], state, jets, u, drive, remaining)
    free,paid = path["energies"][0]
    price = paid+path["fee"]
    bad = bad or not np.isfinite(free+price)
    take = not bad and free-price>1.e-9*max(free,price,1.)
    held = path["cost"][-1]
    held_take = take and bool(np.isfinite(held) and held<0.)
    ready = time.perf_counter()
    if calculate:
        limits,details = b.envelope(spec,path,age)
    else:
        limits,details = np.array([-np.inf,np.inf]),[]
    safe = take and calculate and limits[1]<0.
    rec = dict(action=u, y=y, latent=latent, bad=bad, free=free, offered=price,
               immediate=price-free, local=take, hold=held, hold_take=held_take,
               limits=limits, bound_take=safe, checked=calculate, age=age,
               reader_ms=(decision-start)*1000, hold_ms=(ready-decision)*1000,
               bound_ms=(time.perf_counter()-ready)*1000)
    return path, rec, details


def realized(op,steps,path,future):
    """Evaluate an already fixed proposal offline and provide the fourth, clairvoyant selector."""
    assert len(future)==path["horizon"] and np.array_equal(future[0],path["drive"])
    state = path["states"][0]
    total = float(path["cost"][0])
    prices = [path["energies"][0]]
    for v in future[1:]:
        state = b.advance(op,state,cpu.forcing(v,op.n),steps)
        e = .5*op.inner(state,state)
        total += e[1]-e[0]
        prices.append(e)
    return total, np.asarray(prices)


def blank():
    return dict(r=0,status=-1,substeps=0,interval=np.array([np.nan,np.nan]),anchor=np.nan,canonical=np.nan,
                matrix=np.full((5,5),np.nan),residual=np.nan,radius=np.full(3,np.nan))


def decision_frame(op,spec,jets,names,known,initial,threshold,remaining,eps,t,sites,suffix):
    state,reader,prev = initial
    drive,age = known
    path, core, details = frozen_forecast(op,spec,state,reader,prev,sites,eps,t,jets,drive,age,
                                          remaining,0 in names or G in names)
    start = time.perf_counter()
    actual, energies = realized(op,spec["substeps"],path,suffix)
    clk = (time.perf_counter()-start)*1000
    preview = core["local"] and np.isfinite(actual) and actual<0.
    take = np.array([core["local"],core["hold_take"],core["bound_take"],preview],dtype=bool)
    core.update(actual=actual,preview=preview,truth_ms=clk,unique=min(names),
                branch=np.pad(energies,((0,8-remaining),(0,0)),constant_values=np.nan),
                fixed=np.pad(path["energies"],((0,8-remaining),(0,0)),constant_values=np.nan))
    assert len(details)<=6
    audit = stacked([*details,*[blank() for _ in range(6-len(details))]])
    rows = {}
    branches = []
    for yes in (False, True):
        members = tuple(i for i in names if bool(take[i])==yes)
        if not members:
            continue
        used = core["action"] if yes else np.zeros(8)
        w = path["states"][0][int(yes)]
        en = energies[0,int(yes)]
        price = en+.01*np.mean(used**2)
        for i in members:
            row = dict(core, **{"part_"+k:v for k,v in audit.items()}, accepted=yes, executed=used, cost=price,
                       energy=en, physical=(not np.isfinite(en) or en>threshold),
                       forecast_bad=bool((i==1 and not np.isfinite(core["hold"])) or
                                         (i==3 and not np.isfinite(actual))))
            rows[i] = row
        branches.append((members,(w,fork(reader),torch.from_numpy(used)[None].float())))
    return rows,branches


def lift(x, j, op, k):
    field = lambda key:cpu.unpack(x[key][j:j+1].numpy(),op.n,k)[0]
    return field("incoming"),field("reference_field"),cpu.unpack(x["jets"].numpy(),op.n,k)


def feedback(op,spec,net,x,j,prefix):
    field, zero, jets = lift(x,j,op,spec["cutoff"])
    sites = x["sensors"]
    threshold = float(x["threshold"][j])
    reader,prev = history(net,x,j)
    groups = [(tuple(range(4)),(field,reader,prev))]
    origin = field
    drive = x["history"][-1,j].numpy()
    age = int(x["age"][j])
    actual = x["future"][:,j].numpy()
    timeline = []
    refs = []
    tic = time.perf_counter()
    for i,v in enumerate(actual):
        same = bool(np.array_equal(v,drive))
        assert same or age>=9
        age = age+1 if same else 1
        assert 1<=age<=14
        drive = v
        results, children = {},[]
        for ids,prior_state in groups:
            rows,branches = decision_frame(op,spec,jets,ids,(v,age),prior_state,threshold,8-i,
                                          x["noise"][i,j:j+1],prefix+i,sites,actual[i:])
            results.update(rows)
            children.extend(branches)
        groups = children
        timeline.append(stacked([results[k] for k in range(4)]))
        # Both references are maintained separately. They only enter evaluation.
        both = b.advance(op,np.stack([origin,zero]),cpu.forcing(v,op.n),spec["substeps"])
        origin,zero = both
        refs.append(.5*op.inner(both,both))
        print("period",prefix+i+1,"groups",len(groups),"substeps",
              int(timeline[-1]["part_substeps"][[0,G]].sum()),"seconds",round(time.perf_counter()-tic,3),flush=True)
    return dict(**stacked(timeline),ref=np.stack(refs),future=actual,threshold=threshold)


def review(res):
    x = res
    take = x["accepted"]
    actual = x["actual"]
    assert take.shape==(8,4) and x["action"].shape==(8,4,8)
    assert np.array_equal(take,np.stack([x[k][:,i] for i,k in enumerate(
                          ("local","hold_take","bound_take","preview"))],axis=1))
    assert x["checked"][:,[0,G]].all() and (np.abs(x["executed"])<.300001).all()
    np.testing.assert_array_equal(x["executed"],np.where(take[...,None],x["action"],0.))
    np.testing.assert_allclose(x["cost"],x["energy"]+.01*(x["executed"]**2).mean(2),equal_nan=True)
    np.testing.assert_allclose(x["cost"],np.where(take,x["offered"],x["free"]),equal_nan=True)
    selected = np.where(take,actual,0.)
    first = (x["cost"]-x["ref"][:,0,None]).sum(0)
    delta = selected.sum(0)
    ok = (np.isfinite(first)&np.isfinite(delta))
    discrepancy = abs(delta-first)
    invalid = (~np.isfinite(x["cost"])|x["bad"]|x["forecast_bad"]).any(0)
    missed = (actual<x["limits"][...,0]-1.e-9)|(actual>x["limits"][...,1]+1.e-9)
    active = x["checked"] & np.isfinite(actual)
    return dict(invalid=int(invalid.sum()), invalid_reference=int((~np.isfinite(x["ref"])).any(0).sum()),
                alarm=int((x["physical"]|x["latent"]).any(0).sum()),
                miss=int((active&missed).sum()), unknown=int((~np.isfinite(actual)).sum()),
                telescoping=int((ok&(discrepancy>1.e-8)).sum()),
                largest_error=float(discrepancy[ok].max()) if ok.any() else None,
                unsafe=int(np.sum(np.isfinite(first[[G,3]])&(first[[G,3]]>1.e-8))),
                unique=int((x["unique"]==np.arange(4)).sum()))


@torch.no_grad()
def execute(c, target):
    tic = time.perf_counter()
    x,meta = load(c)
    readers, info = V.controllers(c["env"],*meta["fit"],"cpu")
    assert info["contrast"]["state_id"]==meta["weights"]["contrast"]
    net = readers["contrast"].observer
    spec = V.settings(c["env"],c["scheme"])
    op = b.cert.rr.operator(spec)
    data = feedback(op,spec,net,x,c["origin"],c["prefix"])
    check = review(data)
    stored = {k:torch.from_numpy(np.asarray(v).copy()) for k,v in data.items()}
    return stored,dict(config=c, source_id=meta["source"]["input_id"], weights=meta["weights"]["contrast"],
                       hashes=common.hashes(stored), solver=spec, check=check, elapsed=time.perf_counter()-tic)
