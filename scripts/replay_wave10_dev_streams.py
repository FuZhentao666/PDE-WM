"""Change only the 15 overlapping development stream assignments in each of two directions."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

if __package__:
    from . import check_wave10_streams as rules,wave10_stream_jobs as job
else:
    import check_wave10_streams as rules,wave10_stream_jobs as job

ROOT=Path("outputs/wave10")
EVENTS=("first_physical","first_latent","first_nonfinite")
PREFIX=("20","50","100","200","500")


def plan(recipe):
    def settings(phase):
        return list(recipe(phase,("turb",),(42,),(101,)))
    fits={(c["objective"],c["coverage"]):c for c in settings("feedback_pilot")}
    panels={tuple(c["arms"][0][:2]):c for c in settings("feedback_screen")}
    job.require(set(fits)==set(panels)==set(rules.PANELS),"Changed development methods")
    tasks=[]
    for rule in rules.RULES[1:]:
        for key in rules.PANELS:
            a,b=fits[key],panels[key]
            job.require((a["scale"],a["chunks"],a["n"],a["span"])==(.5,256,32,8) and
                        (b["horizon"],b["n"],b["schedule"])==(500,32,"multi_jump") and
                        b["arms"]==[[*key,g,"history"] for g in rules.SCALES],"Unregistered pilot")
            tasks.append(dict(id=rule+"_"+a["experiment_id"],rule=rule,train=a,panel=b))
    return tasks


def parents(spec):
    result=[]
    for name in ("train","panel"):
        c=spec[name]
        previous=job.read(ROOT/"jobs"/c["experiment_id"]/"status.json")
        job.require(previous["configuration"]==c and previous["source_sha256"]==rules.SRC and
                    previous["git_commit"]==rules.DEV and previous["status"]=="complete","Invalid parent")
        result.append(previous["metrics"])
    return result


def inputs(rule,k,pde,train,n,h,noise,m):
    import torch
    sample,drive=rules.seeds(rule,k)
    generator=torch.Generator().manual_seed(sample)
    idx=torch.randperm(len(train["u"]),generator=generator)[:n]
    initial=train["u"][idx,0]
    perturb=torch.randn(n,h,m,generator=generator)*noise
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(drive)
        fp,_=pde.sample_forcing_schedule(n,h,device=torch.device("cpu"),mode="multi_jump")
    return initial,fp,perturb


def fingerprints(batch):
    from pde_wm.wave10.common import tensor_id
    return {k:tensor_id(x) for k,x in zip(("initial","forcing","noise"),batch,strict=True)}


def check_batches(series):
    job.require(set(series)==set(rules.RULES) and all(len(v)==32 for v in series.values()),"Missing stream hashes")
    for rule in rules.RULES[1:]:
        for k,(old,new) in enumerate(zip(series["original"],series[rule],strict=True)):
            goal={"forcing"} if rule=="drive" and k<15 else (
                  {"initial","noise"} if rule=="sample" and k>=17 else set())
            job.require(set(old)==set(new)=={"initial","forcing","noise"} and
                        {t for t in old if old[t]!=new[t]}==goal,"Unplanned input difference")


def preflight(tasks):
    import torch
    from pde_wm.wave10 import common as cm,feedback,observer,bank
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    job.require(not torch.cuda.is_available(),"Schedule the input check on CPU")
    data=cm.load(cm.dataset("turb",42))
    pack=cm.load(cm.base("turb",42)/"anchor.pt")
    train=data["train_100"]
    meta=data["meta"]
    pde=cm.environment(meta)
    job.require(cm.hashes(train)==pack["info"]["train"] and cm.ident(cm.hashes(pack["anchor"]))==pack["id"],
                "Wrong train split or anchor")
    series={s:[] for s in rules.RULES}
    for k in range(32):
        args=(32,64,meta["noise_std"],meta["num_sensors"])
        true=feedback.example_stream("turb",pde,train,rules.BASE+k,*args)
        for name in rules.RULES:
            x=inputs(name,k,pde,train,*args)
            if name=="original":
                job.require(all(torch.equal(a,b) for a,b in zip(true,x,strict=True)),"Historical generator mismatch")
            series[name].append(fingerprints(x))
    check_batches(series)
    b=bank.case("turb",42,"multi_jump",n=32,horizon=500)
    old={}
    init={}
    for s in tasks[:8]:
        c=s["train"]
        obj=c["objective"]
        fit,panel=parents(s)
        _,warm=observer.restore_observer("turb",42,101,obj,"extended")
        init[obj]=warm["state_id"]
        job.require(fit["warm_id"]==(None if c["coverage"]=="scratch8" else init[obj]) and
                    fit["anchor_id"]==pack["id"] and fit["stream_id"]==cm.ident(pack["info"]["train"]) and
                    fit["episode_len"]==64 and panel["input_id"]==b["input_id"] and
                    panel["evaluation_seed"]==b["eval_seed"] and
                    all(u["state_id"]==fit["state_id"] for u in panel["observer"].values()),"Inconsistent sources")
        old[c["experiment_id"]]=dict(train=job.digest(fit),panel_id=s["panel"]["experiment_id"],
                                      input_id=panel["input_id"],zero_id=panel["zero_id"],
                                      pair_id=panel["rows"]["zero"]["pair_id"])
    return dict(parents=old,warm=init,streams=series,anchor=pack["id"],training=cm.ident(pack["info"]["train"]))


def verify(record,s,pin):
    info=job.checked(record,s,pin)
    train,test=info["training"],info["metrics"]
    c=s["train"]
    job.require(info["rule"]==s["rule"] and info["parent_train"]==c["experiment_id"] and
                info["parent_panel"]==s["panel"]["experiment_id"] and
                all(train[k]==c[k] for k in ("env","ds","seed","objective","coverage","chunks","n","span",
                                             "scale","device","protocol")) and train["final"]["step"]==256 and
                all(x["state_id"]==train["state_id"] for x in test["observer"].values()) and
                test["input_id"]==info["input_id"] and test["zero_id"]==info["zero_id"] and
                len(test["rows"])==5 and info["checked_batches"]==32,"Wrong original feedback conditions")
    for k,x in test["rows"].items():
        job.require(x["n"]==32 and x["horizon"]==500 and x["pair_id"]==info["pair_id"] and
                    set(x["by_horizon"])==set(PREFIX) and
                    all(len(x["by_horizon"][h]["raw_cost"])==32 and
                        x["by_horizon"][h]["zero_cost"]==test["rows"]["zero"]["by_horizon"][h]["raw_cost"]
                        for h in PREFIX),"Invalid horizons")


def execute(spec,work,attempt):
    import torch
    from pde_wm.wave10 import common as cm,feedback,observer,panel
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    job.require(torch.cuda.is_available() and torch.cuda.device_count()==1,"One designated accelerator required")
    registry=job.read(work.parent.parent/"inputs.json")
    check_batches(registry["streams"])
    t=spec["train"]
    rule=spec["rule"]
    stamps=registry["parents"][t["experiment_id"]]
    fit,old=parents(spec)
    job.require(stamps["train"]==job.digest(fit) and stamps["panel_id"]==spec["panel"]["experiment_id"],
                "Changed development receipt")
    calls=work/"calls.jsonl"
    def stream(env,pde,train,seed,n,h,noise,m):
        k=seed-rules.BASE
        job.require((env,n,h,m)==("turb",32,64,16),"Changed training calls")
        data=inputs(rule,k,pde,train,n,h,noise,m)
        job.require(fingerprints(data)==registry["streams"][rule][k],"Unregistered batch")
        with calls.open("a",encoding="ascii",newline="\n") as f:
            f.write(str(k)+"\n")
        return data
    dest=work/"terminal.pt"
    job.require(not dest.resolve().is_relative_to(ROOT.resolve()),"Unsafe fit path")
    original=observer.observer_path
    def target(env,ds,seed,objective,coverage,sensors="default"):
        job.require((env,ds,seed,objective,sensors)==("turb",42,101,t["objective"],"default"),
                    "Unmatched method")
        if coverage=="extended":
            return original(env,ds,seed,objective,coverage,sensors)
        job.require(coverage==t["coverage"],"Unexpected warm state")
        return dest
    def params(section):
        return {k:v for k,v in section.items() if k not in ("kind","experiment_id","hypothesis")}
    with patch.object(feedback,"example_stream",stream),patch.object(feedback,"observer_path",target), \
            patch.object(observer,"observer_path",target):
        new=feedback.run(attempt,**params(t))
        used=[int(k) for k in calls.read_text(encoding="ascii").splitlines()]
        job.require(list(dict.fromkeys(used))==list(range(32)) and
                    all(new[k]==fit[k] for k in ("warm_id","anchor_id","stream_id","episode_len","hardware")) and
                    new["state_id"]==cm.ident(cm.hashes(cm.load(dest)["model"])),"Incomplete or altered fit")
        evaluation=panel.run(attempt,**params(spec["panel"]))
    job.require(all(evaluation[k]==old[k] for k in ("device_name","zero_id","input_id","evaluation_seed")) and
                evaluation["rows"]["zero"]==old["rows"]["zero"] and
                set(evaluation["rows"])==set(old["rows"]),"Different reference trajectories")
    def drop_path(m):
        return {k:v for k,v in m.items() if k!="path"}
    evaluation["observer"]={k:drop_path(v) for k,v in evaluation["observer"].items()}
    return dict(rule=rule,parent_train=t["experiment_id"],parent_panel=stamps["panel_id"],
                training=drop_path(new),metrics=evaluation,checked_batches=32,calls=len(used),
                input_id=stamps["input_id"],zero_id=stamps["zero_id"],pair_id=stamps["pair_id"],
                training_stream=job.digest(registry["streams"][rule]))


def main():
    parser=job.cli(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--shard",type=int,nargs=2,metavar=("I","TOTAL"))
    args=parser.parse_args()
    job.require(args.workers==1 and not args.out.resolve().is_relative_to(ROOT.resolve()),
                "Use one process per card and a new study directory")
    os.environ.update(WAVE10_COMMIT=rules.DEV,WAVE10_OUTPUT=str(ROOT),WAVE10_DATA="data/wave10")
    sys.path.insert(0,str(args.frozen.resolve()))
    from scripts import run_wave10_orchestrator as runner
    from pde_wm.wave10 import recipes
    job.require(runner.REPO.resolve()==args.frozen.resolve() and
                runner.source()==dict(git_commit=rules.DEV,source_sha256=rules.SRC),"Wrong historical source")
    tasks=plan(recipes.recipe)
    pin=job.configuration(__file__,rules.__file__,args.revision,rules.DEV,tasks)
    if args.prepare:
        args.out.mkdir(exist_ok=True,parents=True)
        registry=preflight(tasks)
        job.bind(args.out/"inputs.json",registry)
        job.bind(args.out/"plan.json",dict(pin=pin,tasks=tasks,inputs=job.digest(registry)))
        print("Verified 32 batches per rule and eight historical parent pairs",job.digest(registry))
        return
    job.require(job.read(args.out/"plan.json")==dict(pin=pin,tasks=tasks,inputs=job.digest(job.read(args.out/"inputs.json"))),
                "Missing or mismatched stream preparation")
    if args.index is not None:
        job.child(args,tasks,pin,execute,verify)
        return
    slot,total=args.shard or (0,1)
    job.require(0<=slot<total<=8,"Missing valid card assignment")
    if args.pilot:
        job.require(total==2,"Use two pilot jobs")
        order=[(0,10)[slot]]
    else:
        order=list(range(slot,len(tasks),total))
    with job.lease(args.out,"card_"+str(slot)):
        job.stage(__file__,args,order,tasks,pin,verify)


if __name__=="__main__":
    main()
