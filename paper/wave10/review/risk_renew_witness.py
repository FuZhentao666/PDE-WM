"""Turb future renewal dates. Nominate legal inner points by an adjoint, prove their signs separately."""
import time
import numpy as np
if __package__:
    from . import risk_turb_last as z, risk_tailbound as b
else:
    import risk_turb_last as z, risk_tailbound as b

Z=z.Z
need,flow=z.need,b.cpu
V=np.array([1.,-2.,2.,-1.])/np.sqrt(10.)
EPS=2.**-12


def plan(age,L):
    return b.options(age,L)


def sensitivities(op,constant):
    """At a frozen drive, accumulate the derivative of all later payments on each incoming branch."""
    drive=flow.forcing(constant["drive"],64)
    n=constant["horizon"]
    paid=constant["states"]
    cov=np.zeros_like(paid[0][:1])
    coeff=np.stack([flow.forcing(v,64) for v in np.eye(4)])
    vector=np.zeros((n-1,4))
    for p,sign in enumerate((-1,1)):
        lam=cov.copy()
        fgrad=cov.copy()
        for j in reversed(range(1,n)):
            prev=paid[j-1][p]
            stages=[]
            for _ in range(40):
                prev,points=op.stages(prev,drive)
                stages.append(points)
            np.testing.assert_allclose(prev,paid[j][p],rtol=1.e-11,atol=1.e-12)
            lam[0]+=paid[j][p]
            for x in reversed(stages):
                lam,q=op.backward(x,lam)
                fgrad+=q
            vector[j-1]+=sign*op.inner(coeff,fgrad)
    need(np.isfinite(vector).all(),"adjoint")
    return vector


def coordinates(row,v):
    return np.array([float(a) for a in z.produce(v,row)]) if row else v


def targets(slope,v):
    p=[0]+[z.a.near(z.a.number(q),Z) for q in slope]
    return list(z.choices({"poly":p},v))


def corrections(op,constant,r,changes):
    """Every alternative has the same prefix. Only its final drive may differ."""
    L=constant["horizon"]
    n=len(changes)
    w=np.repeat(constant["states"][r-1],n,axis=0)
    source=np.stack([flow.forcing(c,op.n) for c in changes])
    f=np.concatenate((source,source),axis=0)
    d=np.full(n,constant["cost"][r-1])
    for _ in range(L-r):
        w=b.advance(op,w,f,40)
        charge=.5*op.inner(w,w)
        d+=charge[n:]-charge[:n]
    return d


def search(op,base,age):
    """Float nominations. Neither the actual terminal drive nor its cost is an argument."""
    L=base["horizon"]
    v=base["drive"]
    g=sensitivities(op,base)
    probes=[]
    diagnostics=[]
    for r in plan(age,L):
        if r==L:
            price=float(base["cost"][-1])
            probes.append(dict(r=int(r),trial=[],price=price,estimate=price))
            continue
        a=g[r-1]
        pairs=targets(a,v)
        forces=[coordinates(q,v) for q in pairs]
        values=corrections(op,base,r,forces+[v+EPS*V,v-EPS*V,v+EPS*.5*V,v-EPS*.5*V])
        for d,name,y in zip(forces,pairs,values):
            probes.append(dict(r=int(r),trial=name,price=float(y),estimate=float(base["cost"][-1]+a@(d-v))))
        diagnostics.append(dict(r=int(r),gradient=a.tolist(),test=float(a@V),
                                difference=float((values[2]-values[3])/(2*EPS)),
                                half=float((values[4]-values[5])/EPS)))
    need(all(np.isfinite(q["price"]) for q in probes),"nonfinite candidate")
    return dict(probes=probes,derivatives=diagnostics,small=int(np.argmin([p["price"] for p in probes])),
                large=int(np.argmax([p["price"] for p in probes])))


def terminal_force(v,trial):
    values=z.produce(v,trial)
    out=np.zeros((2,1,2,64,64),np.int64)
    out[:,0,:,4,0]=[z.a.near(-2*w) for w in values[:2]]
    out[:,0,:,0,4]=[z.a.near(-w) for w in values[2:]]
    return z.m.real_field(out)


def certify(state,jets,cmd,v,L,probe,transform=z.m.fft):
    """Recompute the entire price of each nominated drive in directed arithmetic."""
    r,trial=probe["r"],probe["trial"]
    need(1<=r<=L and bool(trial)==(r<L),"inconsistent nomination")
    try:
        before,r0,bills,error=z.prefix(state,jets,cmd,v,min(r,7),transform)
        if not trial:
            force=z.known_drive(v)
        else:
            force=terminal_force(v,trial)
        for _ in range(min(r,7),L):
            before,r0=z.period(before,r0,force,transform)
            bills.append(z.polynomial(before)[0])
            error+=z.pay(before,r0)
        need(len(bills)==L+1,"charges")
        value=sum(bills)
        return dict(bills=bills,error=error,radii=r0,lower=value-error,upper=value+error)
    except ValueError as exc:
        return dict(failed=str(exc))


def point(state,op,jet_array,jets,cmd,v,age,L,transform=z.m.fft):
    tic=time.perf_counter()
    base=b.constant(op,40,state,jet_array,cmd,v,L)
    row=search(op,base,age)
    t=time.perf_counter()
    selected=sorted(set((row["small"],row["large"])))
    proofs=[dict(index=k,**certify(state,jets,cmd,v,L,row["probes"][k],transform)) for k in selected]
    finish=time.perf_counter()
    return dict(row,L=L,age=age,held=float(base["cost"][-1]),immediate=float(base["cost"][0]),proofs=proofs,
                elapsed=finish-tic,search_seconds=t-tic),base


def audit(record,current):
    L,age=record["L"],record["age"]
    choices=plan(age,L)
    need(L-min(choices)>=2 and 3<=L<=8,"scope")
    order=record["probes"]
    gradients=record["derivatives"]
    need([g["r"] for g in gradients]==[q for q in choices if q<L],"dates")
    need(np.isfinite([record["held"],record["immediate"]]).all() and all(
        np.isfinite([p["price"],p["estimate"]]).all() for p in order),"price")
    expected=[]
    for d in gradients:
        g=np.array(d["gradient"])
        need(g.shape==(4,) and np.isfinite(g).all() and abs(g@V-d["test"])<1.e-11,"orientation")
        need(np.isfinite([d["difference"],d["half"]]).all(),"difference")
        expected.extend((d["r"],q) for q in targets(g,current))
    if L in choices:
        expected.append((L,[]))
    need(expected==[(q["r"],q["trial"]) for q in order],"proposal list")
    need([record["small"],record["large"]]==[np.argmin([q["price"] for q in order]),
          np.argmax([q["price"] for q in order])],"nomination")
    ids=sorted({record["small"],record["large"]})
    need(ids==[q["index"] for q in record["proofs"]],"missing extremes")
    for q in record["proofs"]:
        if "failed" in q:
            continue
        estimate=order[q["index"]]["price"]
        need(q["lower"]/Z-2.e-10<=estimate<=q["upper"]/Z+2.e-10,"replay")
        need(len(q["bills"])==L+1 and q["error"]>0 and all(0<=k<Z for k in q["radii"]) and
             q["lower"]==sum(q["bills"])-q["error"] and q["upper"]==sum(q["bills"])+q["error"],
             "bill sum")
    pos=any(w.get("lower",0)>0 for w in record["proofs"])
    neg=any(w.get("upper",0)<0 for w in record["proofs"])
    return dict(positive=pos,negative=neg,opposite=pos and neg,
                stopped=sum("failed" in q for q in record["proofs"]))
