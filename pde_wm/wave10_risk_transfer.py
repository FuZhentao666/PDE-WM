"""Mechanism checks on historical development inputs. Isolated CPU teachers and geometry changes."""
import math
import time
from pathlib import Path
import torch

from pde_wm import wave10_risk_panels as panel
from pde_wm import wave10_risk_modes as modes
from pde_wm.wave10 import common,observer,physical,teaching,fir
from pde_wm.wave10_risk_io import ROOT,digest,read

V=panel.v
S=panel.s
FITS=V.SOURCES[:3]
TYPES=("base","single","mixed")
SETTINGS=("base","layout","single","mixed")
SHIFT=(5,7)


def reference(env,i,variant):
    ds,seed=FITS[i]
    return dict(role="geometry_development",env=env,fit=i,ds=ds,seed=seed,variant=variant,backend="cpu")


def roster(name,parent=None):
    if name in ("signals","signaltrial"):
        pilot=name=="signaltrial"
        assert parent is None
        return [dict(reference(env,i,v),stage="signals",shard=j,teacher_n=256,teacher_h=192,
                     n=16 if pilot else 256,horizon=20 if pilot else 192,precision="native float32")
                for j in range(1 if pilot else 8) for env in ("turb","jets")
                for i in range(1 if pilot else 3) for v in TYPES]
    if name in ("models","modeltrial"):
        return fit_jobs(name,parent)
    if name in ("paired","pairtrial"):
        return evaluation_jobs(name,parent)
    raise ValueError(name)


def geometry(pde,variant):
    """Return the physical readout and the cost Hessian in the project's normalization."""
    if variant in ("base","layout"):
        q,h=physical.maps(pde)
        return q,h,dict(readout_roundoff=0.,gram_roundoff=0.)
    period=pde.dt*pde.substeps
    old=S.project(pde.ctrl_curls.double())
    modes_v,readout,gram=modes.replacement(old,period,variant)
    new=torch.fft.irfft2(S.embed(modes_v,64),norm="forward")
    pde.ctrl_curls.copy_(new.float())
    h=.5*(period**2)*gram+(.01/8)*torch.eye(8,dtype=torch.float64)
    q_native,h_native=physical.maps(pde)
    torch.testing.assert_close(q_native,readout,atol=1.e-7,rtol=3.e-6)
    torch.testing.assert_close(h_native,h.float(),atol=1.e-7,rtol=3.e-6)
    packed=pde.ctrl_curls.double().flatten(1)
    drift=(packed@packed.T/4096-gram).abs().max()
    assert float(drift)<1.e-5
    return readout,h.float(),dict(readout_roundoff=float((q_native-readout).abs().max()),
                                  gram_roundoff=float(drift))


def training_source(c):
    ds,seed=FITS[c["fit"]]
    env=c["env"]
    assert (ds,seed)==(c["ds"],c["seed"]) and c["variant"] in TYPES and c["role"]=="geometry_development"
    assert c["teacher_n"]==256 and c["teacher_h"]==192 and c["shard"] in range(8)
    anchor=common.load(common.base(env,ds)/"anchor.pt")
    assert common.ident(common.hashes(anchor["anchor"]))==anchor["id"]
    raw=common.load(common.dataset(env,ds))
    train,meta=raw["train_100"],raw["meta"]
    assert common.hashes(train)==anchor["info"]["train"]
    pde=common.environment(meta)
    teacher=common.load(teaching.file_for(env,ds,c["shard"]))["meta"]
    old_seed=5000000+100*ds+c["shard"]
    assert teacher["training_seed"]==old_seed and teacher["anchor_id"]==anchor["id"]
    assert teacher["n"]==256 and teacher["horizon"]==192 and teacher["split"]=="train_100"
    idx,u,fp,mode,beta,rnd=teaching._streams(env,ds,train,pde,old_seed,256,192)
    inputs=common.hashes(dict(indices=idx,forcing=fp,feedback=beta,exploration=rnd))
    assert mode=="multi_jump" and common.ident(inputs)==teacher["input_id"]
    proof=dict(inputs=inputs,train=common.ident(anchor["info"]["train"]),anchor_id=anchor["id"],
               teacher_seed=old_seed,source=teacher["input_id"],old_stream=teacher["stream_id"])
    n=c["n"]
    return (pde,meta,anchor["anchor"]["pod_basis"],u[:n].clone(),fp[:n],beta[:n],rnd[:n],proof)


def generate(pde,meta,basis,u,fp,beta,rnd,variant,horizon):
    q,h,errors=geometry(pde,variant)
    native=teaching.layout(meta)
    translated=(native+native.new_tensor(SHIFT))%64
    assert native.shape==translated.shape and len(translation_set(translated))==meta["num_sensors"]
    linear=torch.cat([basis/len(basis),q],1)
    live=torch.ones(len(u),dtype=torch.bool)
    invalid=~live
    alert=~live
    threshold=teaching.energy(u).clamp_min(1.)*100
    store={}
    for k in range(horizon+1):
        z,work=(u.flatten(1)@linear).split((basis.shape[1],8),1)
        obs=u[:,0,native[:,0],native[:,1]]
        if k==0:
            old=pde.observe_sparse(u,meta["num_sensors"],noise_std=0.,sensor_coords=native)[0]
            torch.testing.assert_close(obs,old,atol=0.,rtol=0.)
        energy=teaching.energy(u)
        invalid=invalid|~teaching.finite(u)|~energy.isfinite()
        alert=alert|(energy>threshold)
        live=~(invalid|alert)
        row=dict(clean=obs,z=z,work=work,energy=energy,valid=live,alarm=alert,invalid=invalid)
        if variant=="base":
            row["translated"]=u[:,0,translated[:,0],translated[:,1]]
        if k<horizon:
            command=(-beta*work.clamp(-1.2,1.2)+rnd[:,k]).clamp(-1.2,1.2)
            row["action"]=command
            u=teaching.step(pde,u,command,teaching.f_at(fp,k))
        for key,value in row.items():
            store.setdefault(key,[]).append(value)
        if k%32==0:
            print("teacher",variant,k,int(live.sum()),flush=True)
    payload={k:torch.stack(v,dim=1).contiguous() for k,v in store.items()}
    header=dict(readout=q,weight=basis.T@q,hessian=h,sites=native,translated_sites=translated,
                curls=pde.ctrl_curls)
    report=dict(noise=meta["noise_std"],dt=pde.dt,substeps=pde.substeps,period=pde.dt*pde.substeps,
                invalid=int(invalid.sum()),alarm=int(alert.sum()),valid=int(payload["valid"].sum()),**errors)
    return dict(data=payload,header=header),report


def translation_set(sites):
    return {tuple(v) for v in sites.tolist()}


@torch.no_grad()
def signals(c):
    t=time.monotonic()
    pde,meta,basis,u,fp,beta,rnd,proof=training_source(c)
    raw,report=generate(pde,meta,basis,u,fp,beta,rnd,c["variant"],c["horizon"])
    return raw,dict(config=c,proof=proof,fields=common.hashes(raw["data"]),operators=common.hashes(raw["header"]),
                    elapsed=time.monotonic()-t,**report)


def execute(c,target):
    assert c["backend"]=="cpu" and c["role"]=="geometry_development"
    if c["stage"]=="signals":
        return signals(c)
    if c["stage"]=="models":
        return models(c,target)
    if c["stage"]=="paired":
        return closed_loop(c)
    raise ValueError(c["stage"])


def input_rows(group,revision):
    from pde_wm.wave10_risk_io import entries
    assert group in ("signaltrial","signals","modeltrial","models") and len(revision)==40
    root=ROOT/"geo13"/group
    rows=entries(root,revision)
    for c,f,receipt in rows:
        proof=receipt[-1]
        assert proof["parent_exit"]["code"]==0 and proof["parent_exit"]["pid"]==proof["pid"]
        assert c["role"]=="geometry_development" and c["backend"]=="cpu"
        yield c,dict(group=group,job=f.parent.name,attempt=f.name,digest=proof["records"],
                     revision=revision,config=digest(c),summary=proof["summary"])


def fetch(source,stage):
    assert source["group"] in ("signaltrial","signals","modeltrial","models")
    folder=ROOT/"geo13"/source["group"]/source["job"]
    path=folder/source["attempt"]
    assert folder.parent.name==source["group"] and path.parent==folder
    assert path.resolve().is_relative_to((ROOT/"geo13").resolve())
    c=read(folder/"config.json")
    assert c["stage"]==stage and digest(c)==source["config"]
    receipt=read(path/"status.json")
    assert receipt["git"]==source["revision"] and receipt["state"]=="complete"
    assert common.sha(path/"records.pt")==source["digest"]==receipt["records"]
    assert common.sha(path/"summary.json")==source["summary"]==receipt["summary"]
    info=read(path/"summary.json")
    assert info["config"]==c
    return common.load(path/"records.pt"),info


def fit_jobs(group,parent):
    pilot=group=="modeltrial"
    src="signaltrial" if pilot else "signals"
    inputs={}
    for c,item in input_rows(src,parent):
        key=(c["env"],c["fit"],c["variant"],c["shard"])
        assert key not in inputs
        inputs[key]=item
    blocks=1 if pilot else 3
    count=1 if pilot else 8
    assert len(inputs)==blocks*count*6
    return [dict(reference(e,i,v),stage="models",updates=4 if pilot else 800,
                 shards=[inputs[e,i,"base" if v=="layout" else v,j] for j in range(count)],
                 n=16 if pilot else 2048,horizon=20 if pilot else 192,precision="float32 C, float64 FIR fit")
            for i in range(blocks) for e in ("turb","jets") for v in SETTINGS]


def load_teachers(c):
    shards=[]
    proof=[]
    header=None
    sites=None
    for j,dep in enumerate(c["shards"]):
        pkt,info=fetch(dep,"signals")
        w=info["config"]
        assert (w["env"],w["fit"],w["ds"],w["shard"])==(c["env"],c["fit"],c["ds"],j)
        assert w["variant"]==("base" if c["variant"]=="layout" else c["variant"])
        current=common.hashes(pkt["header"])
        assert info["operators"]==current and info["fields"]==common.hashes(pkt["data"])
        if header is None:
            header,sites=pkt["header"],current
            noise=info["noise"]
        assert sites==current and info["noise"]==noise and w["horizon"]==c["horizon"]
        proof.append(dict(source=info["proof"]["source"],old=info["proof"]["old_stream"],
                          input_id=digest(info["fields"]),invalid=info["invalid"],alarm=info["alarm"]))
        shards.append(pkt["data"])
    assert len({p["source"] for p in proof})==len(proof)
    data={k:torch.cat([a[k] for a in shards]) for k in ("clean","work","action","valid","z")}
    if c["variant"]=="layout":
        data["old"]=data["clean"]
        data["clean"]=torch.cat([a["translated"] for a in shards])
    assert data["valid"].shape==(c["n"],c["horizon"]+1)
    return data,header,noise,proof


def reconstruct(y,old,valid,sd):
    """Fit an affine estimate of original clean sensors from noisy translated sensors."""
    a=y[valid].double()
    b=old[valid].double()
    assert a.shape==b.shape and len(a)>0 and sd>0 and torch.isfinite(a+b).all()
    mu,ref=a.mean(0),b.mean(0)
    a=a-mu
    b=b-ref
    lhs=a.T@a/len(a)
    lhs.diagonal().add_(sd**2)
    rhs=a.T@b/len(a)
    w=torch.linalg.solve(lhs,rhs)
    err=float((lhs@w-rhs).abs().max())
    assert err<1.e-7 and w.isfinite().all()
    return dict(w=w.float(),offset=(ref-mu@w).float()),err


def initialized(data,header,seed):
    torch.manual_seed(seed)
    valid=data["valid"]
    z=data["z"]
    inputs=data["clean"]
    d,m=header["weight"].shape
    net=observer.Observer(inputs.shape[-1],d,m)
    assert valid.any() and valid[:,1:].any()
    with torch.no_grad():
        net.level.fill_(inputs[valid].square().mean().sqrt().clamp_min(.01))
        dy=(inputs[:,1:]-inputs[:,:-1])[valid[:,1:]]
        net.increment.fill_(dy.square().mean().sqrt().clamp_min(.01))
        net.action_rms.fill_(data["work"][valid].square().mean().sqrt().clamp_min(1.e-4))
        net.target.fill_(z[valid].square().mean().sqrt().clamp_min(1.e-4))
        net.direction.copy_(header["weight"])
        h=header["hessian"]
        net.hess.copy_(h/h.diagonal().mean())
    return net


def fit_control(data,header,noise,seed,updates,checkpoint=None,identity=None):
    """C with the original observer loss, initialization, minibatch seeds and optimizer."""
    valid=data["valid"]
    x={k:torch.where(valid[:,:v.shape[1],None],v,0.) for k,v in data.items() if k in ("clean","work","action","z")}
    assert all(v.isfinite().all() for v in x.values())
    x["valid"]=valid
    net=initialized(x,header,seed)
    n,h=valid.shape
    length,size=min(h,64),min(n,256)
    previous=torch.cat((torch.zeros_like(x["action"][:,:1]),x["action"]),dim=1)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0001)
    gen=torch.Generator(device="cpu")
    start,progress=0,[]
    if checkpoint and checkpoint.exists():
        s=common.load(checkpoint)
        assert identity and identity==s["identity"] and seed==s["seed"] and updates==s["updates"]
        net.load_state_dict(s["net"])
        opt.load_state_dict(s["optimizer"])
        start,progress=s["step"],s["progress"]
        assert 0<start<updates
    for t in range(start,updates):
        gen.manual_seed(8_000_000+seed*10000+t)
        i=torch.randint(n,(size,1),generator=gen)
        j=torch.randint(h-length+1,(size,1),generator=gen)+torch.arange(length)
        y,act,z,work,live=(v[i,j] for v in (x["clean"],previous,x["z"],x["work"],valid))
        chances=torch.where(torch.rand(size,1,1,generator=gen)<.25,.35,0.)
        mask=(torch.rand(y.shape,generator=gen)>=chances).float()
        y=y+noise*torch.randn(y.shape,generator=gen)
        before=lambda a:torch.cat([torch.zeros_like(a[:,:1]),a[:,:-1]],1)
        act[:,0]=0.
        pred,u,_=net(y,before(y),mask,before(mask),act)
        loss,state,regret=observer.losses(net,pred,u,z,work,live.float(),"contrast")
        opt.param_groups[0]["lr"]=.003*(.1+.45*(1.+math.cos(math.pi*t/updates)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        assert torch.isfinite(loss)
        if t%50==0 or t==updates-1:
            row=dict(update=t+1,loss=float(loss.detach()),state=float(state.detach()),
                     regret=float(regret.detach()),gradient=float(norm))
            progress.append(row)
            print("training",row,flush=True)
        if checkpoint and (t+1)%200==0 and t+1<updates:
            common.atomic(checkpoint,dict(identity=identity,seed=seed,updates=updates,step=t+1,progress=progress,
                                          net=net.state_dict(),optimizer=opt.state_dict()))
    return net.eval(),progress,start


def models(c,target):
    data,header,noise,proof=load_teachers(c)
    recovery=target.parent/"training.resume.pt"
    stamp=digest([c,proof,common.hashes(header)])
    t=time.monotonic()
    net,trace,start=fit_control(data,header,noise,c["seed"],c["updates"],recovery,stamp)
    t1=time.monotonic()
    linear,report=fir.fit(data,noise)
    t2=time.monotonic()
    recovery_map={}
    fit_error=None
    if c["variant"]=="layout":
        recovery_map,fit_error=reconstruct(data["clean"],data["old"],data["valid"],noise)
    t3=time.monotonic()
    results=dict(contrast=net.state_dict(),fir=linear.state_dict(),map=recovery_map,header=header)
    checksum={k:common.hashes(v) for k,v in results.items()}
    meta=dict(config=c,teacher=proof,identity=stamp,n_valid=int(data["valid"].sum()),hashes=checksum,
              times=dict(contrast=t1-t,fir=t2-t1,map=t3-t2),trace=trace,resumed_at=start,
              reconstruction_residual=fit_error,fir=report)
    return results,meta


def evaluation_jobs(group,parent):
    pilot=group=="pairtrial"
    store={}
    for c,item in input_rows("modeltrial" if pilot else "models",parent):
        key=(c["env"],c["fit"],c["variant"])
        assert c["updates"]==(4 if pilot else 800) and key not in store
        store[key]=item
    assert len(store)==(8 if pilot else 24)
    inputs={(c["env"],c["fit"]):c for c in panel.config("factors") if c["variant"]=="base"}
    jobs=[]
    for e in ("turb","jets"):
        for start in ([16] if pilot else [0,16,32,48]):
            for i in range(1 if pilot else 3):
                q=inputs[e,i]
                assert q["n"]==64 and q["horizon"]==500
                for v in ("single","mixed","layout","base"):
                    jobs.append(dict(reference(e,i,v),stage="paired",bank_n=64,bank_horizon=500,
                               n=16,horizon=20 if pilot else 500,start=start,arms=list(arms(v)),
                               initial=q["initial"],noise=q["noise"],base=store[e,i,"base"],
                               matched=store[e,i,v],precision="complex128 solver, float32 observer"))
    return jobs


def arms(variant):
    assert variant in SETTINGS
    return ("frozen","fir") if variant=="base" else ("frozen","geometry","trained","fir")


def controller(data,rule):
    count=data["header"]["sites"].shape[0]
    hidden,controls=data["header"]["weight"].shape
    direct=rule=="fir"
    net=fir.FIR(count,controls) if direct else observer.Observer(count,hidden,controls)
    net.load_state_dict(data["fir" if direct else "contrast"])
    net.eval().requires_grad_(False)
    return observer.Causal(net)


def proposal(reader,rule,variant,head,sensors,k,prev):
    if rule=="geometry" and variant=="layout":
        r=head["map"]
        y=sensors@r["w"]+r["offset"]
    else:
        y=sensors
    z,q=reader.update(k,y,torch.ones_like(y),prev)
    if rule=="geometry" and variant in ("single","mixed"):
        q=z@head["header"]["weight"]
    monitor=torch.cat([z,q,reader.memory[0]],-1)
    bad=~torch.isfinite(monitor).all(1)|~torch.isfinite(y).all(1)|~torch.isfinite(sensors).all(1)
    alarm=(monitor.abs()>100.).any(1)|bad
    action=torch.where(bad[:,None],0.,-.25*q.clamp(-1.2,1.2))
    return action.double(),q,alarm,bad


def physical_inputs(c,header):
    env=c["env"]
    spec=V.settings(env,"low")
    assert spec["grid"]==64
    v=c["variant"]
    d=c["start"]
    sl=slice(d,d+c["n"])
    assert d>=0 and d+c["n"]<=c["bank_n"]==64 and c["horizon"]<=c["bank_horizon"]==500
    bank,proof=V.inputs(env,c["initial"],c["noise"],c["bank_n"],c["bank_horizon"])
    op=panel.r.Flow(spec,"cpu",v)
    u=S.embed(bank["initial"][sl],64)
    ant,q=bank["jets"],bank["original_readout"]
    if v in ("mixed","single"):
        ant,q,_=modes.replacement(ant,spec["period"],v)
    assert torch.equal(header["readout"],q)
    if v in ("mixed","single"):
        remade=torch.fft.irfft2(S.embed(ant,64),norm="forward").float()
        torch.testing.assert_close(remade,header["curls"],rtol=1.e-6,atol=1.e-7)
    else:
        assert torch.equal(S.project(header["curls"].double()),ant)
    sites=bank["sites"]
    if v=="layout":
        sites=(sites+sites.new_tensor(SHIFT))%64
    assert torch.equal(sites,header["translated_sites" if v=="layout" else "sites"])
    eps=bank["noise"][sl,:c["horizon"]].transpose(0,1).contiguous()
    drive=bank["drive"][sl,:c["horizon"]].transpose(0,1).contiguous()
    src=S.spatial_map(S.forcing_basis(),64,"cpu")
    force=S.linear_combination(drive.reshape(-1,4),src,64).reshape(c["horizon"],c["n"],64,-1)
    maps=S.spatial_map(ant,64,"cpu")
    info=dict(solver=spec,input_id=proof["input_id"],source=proof["inputs"],
              starts=proof["starts"][sl],projected=proof["projected"][sl],
              observed=common.hashes(dict(noise=eps,force=drive,sites=sites,antenna=maps,readout=q)))
    return op,u,force,maps,sites,eps,info


def advance(op,state,f,count):
    return panel.margin.advance(op,state,f,count)


@torch.no_grad()
def simulate(c,base,matched,inputs):
    # The first R slots have sensor-only history. The next R use the same rule with a true one-step check.
    op,u,force,maps,sites,eps,info=inputs
    keys=arms(c["variant"])
    assert tuple(c["arms"])==keys
    readers=[controller(base if rule in ("frozen","geometry") else matched,rule) for rule in keys]
    r,n,h=len(keys),c["n"],c["horizon"]
    zero=u
    w=u[None].repeat(2*r,1,1,1)
    threshold=op.energy(u)[0].clamp_min(1.)*100.
    prev=torch.zeros(2*r,n,8)
    header=matched["header"]
    output={}
    tic=time.perf_counter()
    for t in range(h):
        physical=op.physical(w).float()
        obs=physical[:,:,sites[:,0],sites[:,1]]+eps[t][None]
        updates=[]
        timings=[]
        for j,key in enumerate(keys):
            y=torch.cat([obs[j],obs[r+j]])
            p=torch.cat([prev[j],prev[r+j]])
            start=time.perf_counter()
            updates.append(proposal(readers[j],key,c["variant"],matched,y,t,p))
            timings.append((time.perf_counter()-start)*1000.)
        def pack(i):
            a=torch.stack([q[i] for q in updates])
            return torch.cat((a[:,:n],a[:,n:]),0)
        prop,direction,latent,bad=map(pack,range(4))
        fee=.01*prop.square().mean(-1)
        state=torch.cat([zero,w.flatten(0,1),w[r:].flatten(0,1)],0)
        sources=force[t].repeat(1+3*r,1,1)
        sources[n:(1+2*r)*n]+=S.linear_combination(prop.reshape(-1,8),maps,64)
        evolved=advance(op,state,sources,info["solver"]["substeps"])
        zero=evolved[:n]
        full,free=evolved[n:].view(3*r,n,64,33).split([2*r,r])
        paid=op.energy(full)[0]+fee
        reference=op.energy(zero)[0]
        null=op.energy(free)[0]
        bad|=~torch.isfinite(paid)
        bad[r:]|=~torch.isfinite(null)
        take=V.accept(paid[r:],null,~bad[r:])
        active=torch.cat((torch.ones_like(take),take),0)
        w=torch.cat([full[:r],V.pair(take,full[r:],free)])
        used=torch.where(active[...,None],prop,0.)
        prev=used.float()
        energy=op.energy(w)[0]
        cost=energy+.01*used.square().mean(-1)
        # Save truth only after both policies have selected and advanced. No target flows into a reader.
        truth=physical.flatten(2)@header["readout"]
        fields=dict(direction=direction,target=truth,action=prop,executed=used,accepted=active,
                    initial_free=null,proposed=paid,cost=cost,energy=energy,zero=reference,
                    bad=bad,latent=latent,physical=~torch.isfinite(energy)|(energy>threshold),
                    reference=~torch.isfinite(reference)|(reference>threshold),
                    selection_ms=torch.tensor(timings,dtype=torch.float64))
        for k,v in fields.items():
            output.setdefault(k,[]).append(v.clone())
        if (t+1)%50==0 or t+1==h:
            print("period",t+1,"time",round(time.perf_counter()-tic,3),flush=True)
    return {k:torch.stack(v) for k,v in output.items()}


def audit(c,x):
    r,n,h=len(c["arms"]),c["n"],c["horizon"]
    ch=x["accepted"]
    assert x["executed"].shape==(h,2*r,n,8) and ch.shape==(h,2*r,n)
    assert ch[:,:r].all() and torch.equal(ch[:,r:],V.accept(x["proposed"][:,r:],x["initial_free"],
                                                          ~x["bad"][:,r:]))
    assert not (x["executed"].abs()>.3000001).any()
    assert torch.equal(x["executed"],torch.where(ch[...,None],x["action"],0.))
    for k in ("action","direction","target"):
        torch.testing.assert_close(x[k][0,:r],x[k][0,r:],atol=2.e-6,rtol=2.e-5,equal_nan=True)
    torch.testing.assert_close(x["cost"],x["energy"]+.01*x["executed"].square().mean(-1),equal_nan=True)
    torch.testing.assert_close(x["cost"][:,:r],x["proposed"][:,:r],equal_nan=True)
    torch.testing.assert_close(x["cost"][:,r:],torch.where(ch[:,r:],x["proposed"][:,r:],x["initial_free"]),
                               equal_nan=True)
    return dict(invalid=int(x["bad"].any(0).sum()),invalid_reference=int((~x["zero"].isfinite()).any(0).sum()),
                alarm=int((x["physical"]|x["reference"][:,None]|x["latent"]).any(0).sum()),
                periods=(3*r+1)*n*h)


def closed_loop(c):
    start=time.monotonic()
    model={}
    tags={}
    for key in ("base","matched"):
        x,m=fetch(c[key],"models")
        v="base" if key=="base" else c["variant"]
        src=m["config"]
        assert (src["variant"],src["fit"],src["env"],src["ds"])==(v,c["fit"],c["env"],c["ds"])
        assert m["hashes"]=={n:common.hashes(t) for n,t in x.items()}
        tags[key]=dict(identity=m["identity"],weights=digest(m["hashes"]),
                       inputs=[z["source"] for z in m["teacher"]])
        model[key]=x
    assert tags["base"]["inputs"]==tags["matched"]["inputs"]
    inputs=physical_inputs(c,model["matched"]["header"])
    x=simulate(c,model["base"],model["matched"],inputs)
    report=audit(c,x)
    return x,dict(config=c,training=tags,**inputs[-1],check=report,elapsed=time.monotonic()-start)
