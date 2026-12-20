"""Old Turb histories. Change the permission to act on one uncertain terminal step."""
from pathlib import Path
import time
import numpy as np
import torch
from paper.wave10.review import risk_turb_last as core, risk_fixed_fft as kernel
from pde_wm import wave10_risk_tail_feedback as f
from pde_wm.wave10_risk_reveal import LIB, KERNEL
from pde_wm.wave10 import common
from pde_wm.wave10_risk_io import digest

RULES=("local","known","hold1","guard1","preview1")
PILOT=((0,1),(0,5),(0,7),(0,9))
LABEL="last_development"
VER=f.PREFIX


def roster(name,parent):
    assert name in ("trial","field") and parent==VER
    old=f.roster("guard",parent)+f.roster("taudit",parent)
    rows=[dict(c,role=LABEL,stage=name,original=c["stage"],kernel=KERNEL,
               precision="C float32, flux complex128, exact bounds Q54 Z144")
          for c in old if c["scheme"]=="low" and c["env"]=="turb" and
          (((c["fit"],c["origin"]) in PILOT)==(name=="trial"))]
    assert len(rows)==(4 if name=="trial" else 44)
    return sorted(rows,key=lambda c:(-int(c["origin"] in (4,7,9,13,15)),c["fit"],c["origin"]))


def select(names,op,spec,initial,sites,eps,t,jets,actuators,v,age,remaining,transform):
    """State at t, its current drive with inclusive age, and no further truth."""
    state,reader,prev=initial
    path,u,_=f.frozen_forecast(op,spec,state,reader,prev,sites,eps,t,jets,v,age,remaining,False)
    options=f.b.options(age,remaining)
    n=remaining-min(options)
    proof=None
    if n==1 and (0 in names or 3 in names):
        proof=core.inspect(state,actuators,u["action"],v,remaining-1,remaining in options,transform)
    yes=u["hold_take"]
    safe=n==0 and yes
    if n==1 and proof is not None and proof["interval"] is not None:
        safe=bool(u["local"] and proof["interval"][1]<0)
    decision=[u["local"],n==0 and yes,n<=1 and yes,safe]
    info={k:u[k] for k in ("action","y","latent","bad","free","offered","immediate","local","hold",
                            "age","reader_ms","hold_ms")}
    return path,dict(info,unknown=n),decision,proof


def feedback(net,x,j,op,spec,transform):
    field,zero,jets=f.lift(x,j,op,21)
    actuator=core.a.field(x["jets"].numpy())
    reader,prev=f.history(net,x,j)
    groups=[(tuple(range(5)),(field,reader,prev))]
    prior=field
    drive=x["history"][-1,j].numpy()
    future=x["future"][:,j].numpy()
    age=int(x["age"][j])
    threshold=float(x["threshold"][j])
    timeline,refs,proofs,states=[],[],[],[]
    tic=time.perf_counter()
    for i,v in enumerate(future):
        is_same=np.array_equal(drive,v)
        assert is_same or age>=9
        age=age+1 if is_same else 1
        drive=v
        children,results=[],{}
        for ids,initial in groups:
            path,u,choose,receipt=select(ids,op,spec,initial,x["sensors"],x["noise"][i,j:j+1],492+i,
                                         jets,actuator,v,age,8-i,transform)
            proof=-1
            if receipt is not None:
                proof=len(proofs)
                proofs.append(dict(t=493+i,arms=list(ids),**receipt))
                state=initial[0]
                half=np.concatenate([state[:22,:22],state[-21:,:22]])
                states.append(np.stack([half.real,half.imag]))
                print("event",493+i,ids,proof,round(receipt["seconds"],2),flush=True)
            # Evaluate the saved choices. Only the fifth choice uses this information.
            start=time.perf_counter()
            actual,energy=f.realized(op,40,path,future[i:])
            truth_ms=(time.perf_counter()-start)*1000
            choose.append(u["local"] and u["unknown"]<=1 and np.isfinite(actual) and actual<0.)
            for yes in (False,True):
                members=tuple(p for p in ids if bool(choose[p])==yes)
                if not members:
                    continue
                action=u["action"] if yes else np.zeros(8)
                price=u["offered"] if yes else u["free"]
                paid=energy[0,int(yes)]
                for p in members:
                    results[p]=dict(u,accepted=yes,executed=action,actual=actual,cost=price,energy=paid,
                                    truth_ms=truth_ms,proof=proof,unique=min(ids),
                                    physical=not np.isfinite(paid) or paid>threshold)
                children.append((members,(path["states"][0][int(yes)],f.fork(initial[1]),
                                           torch.from_numpy(action)[None].float())))
        groups=children
        timeline.append(f.stacked([results[k] for k in range(5)]))
        pair=f.b.advance(op,np.stack([prior,zero]),f.cpu.forcing(v,64),40)
        prior,zero=pair
        refs.append(.5*op.inner(pair,pair))
        print("period",493+i,"seconds",round(time.perf_counter()-tic,2),flush=True)
    # The shared tensor hash requires a nonempty view. An all-zero placeholder for no events
    # is checked before export and never enters the list of evaluated fields.
    witness=np.stack(states) if states else np.zeros((1,2,43,22),np.float64)
    return dict(**f.stacked(timeline),ref=np.stack(refs),future=future,threshold=threshold),proofs,witness


def check(x,proofs):
    take=x["accepted"]
    assert take.shape==(8,5) and (np.abs(x["action"])<.300001).all()
    np.testing.assert_array_equal(x["executed"],np.where(take[...,None],x["action"],0.))
    np.testing.assert_allclose(x["cost"],x["energy"]+.01*(x["executed"]**2).mean(2),equal_nan=True)
    assert np.array_equal(take[:,0],x["local"][:,0])
    for col in (0,3):
        np.testing.assert_array_equal(x["proof"][:,col]>=0,x["unknown"][:,col]==1)
    for j,a in enumerate(proofs):
        i=a["t"]-493
        ids=a["arms"]
        assert np.all(x["proof"][i,ids]==j) and (0 in ids or 3 in ids)
        if a["series"]:
            assert core.intersection(a["series"])==a["interval"]
        if 3 in ids:
            assert take[i,3]==bool(x["local"][i,3] and a["interval"] is not None and a["interval"][1]<0)
    invalid=(x["bad"]|~np.isfinite(x["cost"])|~np.isfinite(x["actual"])|~np.isfinite(x["hold"])).any(0)
    total=(x["cost"]-x["ref"][:,0,None]).sum(0)
    gap=np.abs(total-np.where(take,x["actual"],0.).sum(0))
    return dict(invalid=int(invalid.sum()),invalid_reference=int((~np.isfinite(x["ref"])).any(0).sum()),
                alarm=int((x["latent"]|x["physical"]).any(0).sum()),events=len(proofs),
                missing=sum(q["interval"] is None for q in proofs),
                positive=int((total[[1,3,4]]>1.e-8).sum()),
                telescope=float(np.max(gap)) if np.isfinite(gap).all() else None)


@torch.no_grad()
def execute(c,target):
    assert c["role"]==LABEL and c["env"]=="turb" and c["prefix"]==492 and c["scheme"]=="low"
    assert common.sha(LIB)==KERNEL==c["kernel"]
    transform=kernel.Transform(LIB)
    if c["stage"]=="trial":
        kernel.parity(transform)
    x,meta=f.load(dict(c,role=f.prior.ROLE,stage=c["original"]))
    spec=f.V.settings("turb","low")
    assert spec["grid"]==64 and spec["cutoff"]==21 and spec["substeps"]==40
    op=f.b.cert.rr.operator(spec)
    readers,info=f.V.controllers("turb",*meta["fit"],"cpu")
    assert info["contrast"]["state_id"]==meta["weights"]["contrast"]
    data,proofs,raw=feedback(readers["contrast"].observer,x,c["origin"],op,spec,transform)
    metrics=check(data,proofs)
    saved={k:torch.from_numpy(np.asarray(v).copy()) for k,v in dict(data,field=raw).items()}
    modules=[Path(m.__file__) for m in (core,core.m,core.v,core.a,kernel,f,f.b)]
    files={p.name:common.sha(p) for p in modules+[kernel.SOURCE,Path(__file__)]}
    return saved,dict(config=c,source=meta["source"]["input_id"],weights=meta["weights"]["contrast"],
                      modules=files,solver=spec,results=common.hashes(saved),check=metrics,
                      receipt=digest(proofs),proofs=proofs)
