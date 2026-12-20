"""Collect teaching streams at the assigned support. Sensor shifts reuse the base stream."""
import time
import torch
from pde_wm import wave10_exchange_supply as s, wave10_risk_transfer as tr
from pde_wm.wave10_risk_io import digest,read
from scripts import check_wave10_exchange as proof

cm,plan=s.cm,s.plan
VARS=("base","single","mixed")
AUDIT="f31346abfef3c0108f8889b301ce2c0863ddb442a79dba0817b67037be34e99a"


def gate():
    assert cm.sha(proof.GATE)==AUDIT
    note=read(proof.GATE)
    assert note["allowed"] and note["registration"]==s.LOCK
    return note


def design(row,variant,ref):
    assert variant in VARS
    fields={k:row[k] for k in ("env","ds","seed","id","block")}
    return dict(fields,stage="refits",variant=variant,backend="cpu",role=s.LABEL,
                n=256,horizon=192,shards=8,updates=800,precision="native CPU float32 teacher and C, float64 FIR fit",
                training=str(plan.HOME),proof=ref,registration=s.LOCK,physical=AUDIT)


def roster(name,parent):
    assert name=="refits" and parent==proof.SUPPLY
    audit=gate()
    refs=s.deposited(parent)
    assert refs==audit["supply"]
    def order(c):
        return (c["env"]=="jets",c["variant"]!="base",digest(c))
    return sorted([design(q,v,refs[q["id"]]) for q in plan.schedule() for v in VARS],key=order)


def inputs(env,ds):
    pack=cm.load(cm.base(env,ds)/"anchor.pt")
    assert cm.ident(cm.hashes(pack["anchor"]))==pack["id"]
    obj=cm.load(cm.dataset(env,ds))
    train=obj["train_100"]
    assert cm.hashes(train)==pack["info"]["train"]
    return obj["meta"],train,pack


def streams(meta,train,pack,j,c):
    env,ds=c["env"],c["ds"]
    seed=5000000+100*ds+j
    pde=cm.environment(meta)
    idx,u,fp,mode,beta,rnd=tr.teaching._streams(env,ds,train,pde,seed,c["n"],c["horizon"])
    assert mode=="multi_jump"
    identity=cm.hashes(dict(indices=idx,forcing=fp,feedback=beta,exploration=rnd))
    h=dict(env=env,ds=ds,split="train_100",anchor_id=pack["id"],training_seed=seed,input_id=digest(identity),
           inputs=identity,shard=j,variant=c["variant"],configuration=digest(c))
    return h,(pde,meta,pack["anchor"]["pod_basis"],u,fp,beta,rnd,c["variant"],c["horizon"])


@torch.no_grad()
def shard(root,c,j,inputs):
    started=time.monotonic()
    h,source=streams(*inputs,j,c)
    file=root/f"teacher_{j}.pt"
    resumed=file.exists()
    if not resumed:
        data,info=tr.generate(*source)
        fields=cm.hashes(data["data"])
        stamp=dict(h,**info,fields=fields,operators=cm.hashes(data["header"]),stream_id=digest(fields),
                   elapsed=time.monotonic()-started)
        cm.atomic(file,dict(**data,stamp=stamp))
        del data
    values=cm.load(file)
    proof=values["stamp"]
    assert all(h[k]==proof[k] for k in h)
    assert proof["operators"]==cm.hashes(values["header"]) and proof["fields"]==cm.hashes(values["data"])
    assert proof["stream_id"]==digest(proof["fields"])
    return values,dict(proof,sha=cm.sha(file),resumed=resumed)


def materialize(streams,variant):
    assert len(streams)==8 and variant in tr.SETTINGS
    head,base=streams[0]["header"],streams[0]["stamp"]
    for i,row in enumerate(streams):
        stamp=row["stamp"]
        assert stamp["operators"]==base["operators"] and stamp["noise"]==base["noise"]
        assert stamp["shard"]==i and stamp["variant"]==("base" if variant=="layout" else variant)
        assert stamp["configuration"]==base["configuration"]
    x={k:torch.cat([q["data"][k] for q in streams]) for k in ("clean","work","action","valid","z")}
    if variant=="layout":
        x["old"]=x["clean"]
        x["clean"]=torch.cat([q["data"]["translated"] for q in streams])
    return x,head,base["noise"]


def fit(root,c,variant,streams):
    data,header,noise=materialize(streams,variant)
    assert data["valid"].shape==(c["n"]*c["shards"],c["horizon"]+1)
    stamp=digest([c,variant,[v["stamp"]["stream_id"] for v in streams],cm.hashes(header)])
    started=time.monotonic()
    checkpoint=root/f"resume_{variant}.pt"
    net,trace,resumed=tr.fit_control(data,header,noise,c["seed"],c["updates"],checkpoint,stamp)
    t1=time.monotonic()
    linear,report=tr.fir.fit(data,noise)
    t2=time.monotonic()
    mapping,err={},None
    if variant=="layout":
        mapping,err=tr.reconstruct(data["clean"],data["old"],data["valid"],noise)
    t3=time.monotonic()
    models=dict(contrast=net.state_dict(),fir=linear.state_dict(),map=mapping,header=header)
    hashes={k:cm.hashes(v) for k,v in models.items()}
    info=dict(variant=variant,n_valid=int(data["valid"].sum()),identity=stamp,noise=noise,hashes=hashes,
              trace=trace,resumed_at=resumed,fir=report,reconstruction_residual=err,
              times=dict(contrast=t1-started,fir=t2-t1,map=t3-t2))
    return models,info


def execute(c,target):
    receipt=gate()
    ref=receipt["supply"][c["id"]]
    assigned=next(q for q in plan.schedule() if q["id"]==c["id"])
    assert c==design(assigned,c["variant"],ref)
    want=next(q for q in s.deposits() if q["id"]==c["id"])
    ready=read(cm.base(c["env"],c["ds"])/"ready.json")
    assert ref["input"]==s.verify(want,ready)
    raw=inputs(c["env"],c["ds"])
    root=target.parent
    streams=[]
    teachers=[]
    for j in range(c["shards"]):
        data,m=shard(root,c,j,raw)
        streams.append(data)
        teachers.append(m)
        print("done shard",j,m["elapsed"],flush=True)
    assert len({v["input_id"] for v in teachers})==c["shards"]
    results={}
    infos={}
    for name in (("base","layout") if c["variant"]=="base" else (c["variant"],)):
        results[name],infos[name]=fit(root,c,name,streams)
    return results,dict(config=c,teachers=teachers,models=infos)
