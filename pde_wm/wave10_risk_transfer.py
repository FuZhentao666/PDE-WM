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
    raise ValueError(c["stage"])
