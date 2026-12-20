"""Audit the fixed-command intervention against the original development ledger."""
import gzip
import json
from pathlib import Path
import argparse
import numpy as np
if __package__:
    from . import risk_exchange_metrics as stats, risk_transfer_review as dev
else:
    import risk_exchange_metrics as stats, risk_transfer_review as dev

REV="dd997fdff11bfd247f7039f388e30cf6e64fa8cc"
rt,need=dev.rt,stats.need


def receipt(root):
    base,orig=rt.panel(root,"transfer")
    dev.check_origins(root,base)
    src=dev.ledger(root,base)
    index=dev.dependencies(src)
    m,x=rt.panel(root,"swap")
    raw=json.loads(gzip.decompress((root/"swap"/"receipts.json.gz").read_bytes()))
    need(m["ledger"]==dev.reg.digest(raw) and m["revision"]==REV and set(raw)=={"probe","exchange"},"history")
    need(x["gain"].shape==(72,5,5,2,16),"swap shape")
    old={}
    for i,r in enumerate(base["roster"]):
        c=base["jobs"][r["index"]]["config"]
        if r["policy"]=="raw" and c["variant"]!="layout" and r["arm"] in (
                "fir","frozen" if c["variant"]=="base" else "trained"):
            old[c["env"],c["fit"],c["start"],c["variant"],int(r["arm"]=="fir")]=i
    need(len(old)==144,"parent methods")
    times=[]
    jobs={}
    for stage,expected in (("probe",6),("exchange",72)):
        batch=raw[stage]
        need(batch["version"]==REV and any(v.split()[0]=="0" for v in batch["exits"].values())
             and len(batch["jobs"])==expected,"closure")
        for j,entry in enumerate(batch["jobs"]):
            dev.work.check_attempt(entry,REV)
            last=entry["attempts"][-1]
            need(last["parent_exit"]["pid"]==last["pid"] and last["parent_exit"]["code"]==0,"child")
            meta=entry["info"]
            c=entry["config"]
            ref=c["source"]
            parent,terms=index["paired",ref["job"]]
            key=(c["env"],c["fit"],c["start"],c["variant"])
            need(c==meta["config"] and c["stage"]==stage and tuple(c["receivers"])==stats.DEST
                 and c["horizon"]==(20 if stage=="probe" else 500) and c["n"]==16
                 and tuple(meta["rules"])==stats.RULES and entry["job"]==f"{stage}_{j:04d}_{dev.reg.digest(c)[:10]}",
                 "design")
            need(terms["attempt"]==ref["attempt"] and ref["config"]==dev.reg.digest(parent["config"])
                 and ref["records"]==terms["records"] and ref["summary"]==terms["summary"]
                 and ref["revision"]==dev.STAGES["paired"] and meta["training"]==parent["training"]
                 and all(parent["config"][k]==c[k] for k in ("env","variant","fit","start","noise","initial")),
                 "parent ledger")
            need(all(meta["reference"][k]==parent[k] for k in ("input_id","solver","observed","projected","starts"))
                 and meta["power_error"]<1.e-11 and meta["gram_error"]<1.e-11,"physical inputs")
            if stage=="probe":
                need(key[1:3]==(0,16) and meta["diagonal_max"]<1.e-10 and not meta["invalid"],"pilot")
            else:
                need(key not in jobs and key[-1] in stats.ORIGINS,"duplicate")
                jobs[key]=j
                a=stats.DEST.index(key[-1])
                for r in (0,1):
                    pos=old[(*key,r)]
                    for col in ("zero","nonzero","effort"):
                        np.testing.assert_allclose(x[col][j,:,a,r],orig[col][pos],rtol=2.e-11,atol=2.e-10)
                    if not meta["different"]:
                        np.testing.assert_allclose(x["cost"][j,:,a,r],orig["cost"][pos],rtol=2.e-11,atol=2.e-10)
            times.append(dict(stage=stage,job=entry["job"],env=c["env"],fit=c["fit"],start=c["start"],
                 variant=c["variant"],attempts=len(entry["attempts"]),seconds=sum(a["seconds"] for a in entry["attempts"]),
                 **{k:meta[k] for k in ("gram_error","power_error","diagonal_max","different","invalid")}))
    need(len(jobs)==72,"assignments")
    return times,jobs,x


def flatten(jobs,x,env):
    ids=np.array([[[jobs[env,i,k,v] for v in stats.ORIGINS] for k in (0,16,32,48)] for i in range(3)])
    # [fit, chunk, source, clock, receiver, controller, start] -> [fit, clock, arm, start]
    return {k:a[ids].transpose(0,3,2,5,4,1,6).reshape(3,5,30,64)
            for k,a in x.items() if not k.startswith("first_")}


def review(root,out):
    times,jobs,x=receipt(root)
    tables={"times":times}
    for e in ("turb","jets"):
        for name,rows in stats.analyze(e,flatten(jobs,x,e)).items():
            tables.setdefault(name,[]).extend(rows)
    for name,rows in tables.items():
        rt.write_table(out/("swap_"+name+".csv"),rows)
        print(name,len(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    opts=p.parse_args()
    review(opts.root,opts.out)
