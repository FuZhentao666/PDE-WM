"""Check completed training inputs, model bytes and failure masks. No holdout scoring."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
import math
import multiprocessing
from pathlib import Path

import torch

from pde_wm import wave10_exchange_fit as fit
from pde_wm.wave10_risk_io import digest, read, records
from paper.wave10.review import risk_tables as rt


TRAIN="64292bea59971afac4f21387f1f6c25f0ecd283c"
s, plan, cm, proof = fit.s, fit.plan, fit.cm, fit.proof
need = rt.require
COMMON=("action","clean","work","z","energy","valid")


def teacher(filepath, summary, expected):
    data=filepath.read_bytes()
    need(hashlib.sha256(data).hexdigest()==summary["sha"],"changed shard")
    obj=torch.load(io.BytesIO(data),map_location="cpu",weights_only=True)
    q=obj["stamp"]
    need(all(q[k]==v for k,v in expected.items()),"sampling mismatch")
    need(q=={k:v for k,v in summary.items() if k not in ("sha","resumed")},"shard receipt")
    x=obj["data"]
    need(cm.hashes(x)==q["fields"] and digest(q["fields"])==q["stream_id"],"shard payload")
    need(cm.hashes(obj["header"])==q["operators"],"geometry mismatch")
    valid=x["valid"]
    need(valid.dtype==torch.bool and valid.shape==(256,193) and not (valid[:,1:]&~valid[:,:-1]).any(),
         "bad mask history")
    need(torch.equal(valid,~(x["invalid"]|x["alarm"])) and int(valid.sum())==q["valid"],"mask mismatch")
    for k in ("alarm","invalid"):
        need(int(x[k][:,-1].sum())==q[k],"different failure count")
    for k in ("clean","work","action","z","translated","energy"):
        if k in x:
            v=x[k]
            need(v.shape[:2]==(256,192 if k=="action" else 193),"shard shape")
            need(torch.isfinite(v[valid[:,:v.shape[1]]]).all(),"invalid unmasked data")
    used=valid[:,:-1]
    need(torch.all(x["action"][used].abs()<=1.200001),"teacher control cap")
    return dict(omitted_frames=int((~valid).sum()),failed_paths=int((~valid[:,-1]).sum()),
                common=digest({k:q["fields"][k] for k in COMMON}))


def model(c, v, obj, a, shards):
    need(set(obj)=={"contrast","fir","map","header"} and set(obj)==set(a["hashes"]),"model contents")
    actual={k:cm.hashes(values) for k,values in obj.items()}
    need(actual==a["hashes"] and bool(actual["map"])==(v=="layout"),"weight bytes")
    need(all(actual["header"]==t["operators"] for t in shards),"changed input operators")
    need(all(torch.isfinite(w).all() for g in obj.values() for w in g.values() if torch.is_tensor(w)),
         "invalid model")
    key=digest([c,v,[t["stream_id"] for t in shards],actual["header"]])
    need(key==a["identity"] and a["variant"]==v and sum(t["valid"] for t in shards)==a["n_valid"],
         "unbound refit")
    need([r["update"] for r in a["trace"]]==list(range(1,801,50))+[800] and
         all(math.isfinite(z) for r in a["trace"] for z in r.values()),"incomplete optimization")
    return dict(setting=v,identity=key,contrast=digest(actual["contrast"]),fir=digest(actual["fir"]),
                mapping=digest(actual["map"]) if v=="layout" else "",header=digest(actual["header"]),
                valid=a["n_valid"],updates=a["trace"][-1]["update"],resumed=a["resumed_at"],
                **{"seconds_"+k:a["times"][k] for k in ("contrast","fir","map")})


def block(spec):
    key, jobs=spec
    base=jobs["base"][0]
    need(set(jobs)==set(fit.VARS) and key==base["id"],"sibling assignment")
    x=fit.inputs(base["env"],base["ds"])
    need(x[2]["id"]==base["proof"]["input"]["anchor"],"wrong basis")
    # The environmental seed is held across supports. Regenerate only random
    # inputs, once per block and shard. No physical step or optimizer is called.
    generated=[fit.streams(*x,j,base)[0] for j in range(8)]
    stream_rows=[]
    model_rows=[]
    logs=[]
    for variant in fit.VARS:
        c,path,chain=jobs[variant]
        info=read(path/"summary.json")
        need(c==dict(base,variant=variant)==info["config"],"changed specification")
        need(len(info["teachers"])==8,"missing teaching shard")
        label=dict(block=key,env=c["env"],fit=c["block"],variant=variant,job=path.parent.name)
        for j,(t,ref) in enumerate(zip(info["teachers"],generated,strict=True)):
            expect=dict(ref,configuration=digest(c),variant=variant)
            observed=teacher(path.parent/f"teacher_{j}.pt",t,expect)
            stream_rows.append(dict(label,shard=j,seed=t["training_seed"],input_id=t["input_id"],
                    stream_id=t["stream_id"],sha=t["sha"],alarm=t["alarm"],invalid=t["invalid"],
                    valid=t["valid"],seconds=t["elapsed"],resumed=t["resumed"],**observed))
        models=records(path)
        settings={"base","layout"} if variant=="base" else {variant}
        need(set(models)==settings==set(info["models"]),"missing trained variant")
        for v in sorted(settings):
            r=model(c,v,models[v],info["models"][v],info["teachers"])
            model_rows.append(dict(label,**r))
        logs.append(dict(label,config=c,attempts=chain,summary=info))
    return key,stream_rows,model_rows,logs


def census(history,shards,models):
    source=Counter(t["input_id"] for t in shards)
    need(len(source)==512 and set(source.values())=={3},"unexpected input repeats")
    need(len(shards)==1536 and len(models)==256,"fit inventory")
    audit={}
    for k,rows in (("common",shards),("stream_id",shards),("contrast",models),("fir",models)):
        values={q[k] for q in rows}
        audit[k]=dict(n=len(rows),unique=len(values))
        need(len(values)==len(rows),"unexpected repeat "+k)
    historical={key:set() for key in ("teacher_input","teacher_stream")}
    for rec in history["rows"]:
        for key,value,_,_ in plan.audit._fields(rec):
            if key in historical:
                historical[key].add(value)
    for field,values in (("teacher_input",set(source)),("teacher_stream",{r["stream_id"] for r in shards})):
        overlap=sorted(values&historical[field])
        audit[field]=dict(unique=len(values),historical=len(historical[field]),intersection=overlap)
        need(not overlap,"collision "+field)
    return audit


def run(out,workers):
    rev=plan.prior.revision()
    note=s.sealed()
    gate=fit.gate()
    need(not out.exists() and 1<=workers<=8,"use a fresh evidence directory with 1-8 CPU workers")
    need(cm.sha(plan.HISTORY)==note["archive"],"historical file")
    tasks=s.closed("refits",TRAIN)
    want=fit.roster("refits",proof.SUPPLY)
    need(len(tasks)==192 and want==[c for c,_,_ in tasks],"refit plan")
    jobs={row["id"]:{} for row in plan.schedule()}
    for c,p,chain in tasks:
        need(digest(c)==chain[-1]["configuration"] and chain[-1]["state"]=="complete","unbound job")
        jobs[c["id"]][c["variant"]]=(c,p,chain)
    stream_rows=[]
    model_rows=[]
    logs=[]
    teachers={}
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context("fork")) as pool:
        for key,shards,models,bundle in pool.map(block,jobs.items()):
            stream_rows.extend(shards)
            model_rows.extend(models)
            logs.extend(bundle)
            teachers[key]=bundle[0]["summary"]["teachers"]
            print("verified training",key,flush=True)
    history=plan.audit.load_history(plan.HISTORY)
    need(digest(history)==note["history"]==gate["audit"]["history_digest"],"history identity")
    coverage=census(history,stream_rows,model_rows)
    rows,claims=proof.population(gate["supply"],teachers)
    need(claims==gate["claims"],"holdout identity changed")
    final=plan.audit.audit(rows,history)
    need(not final["assignment_gaps"] and final["status"]=="no_match_in_checked_inputs"
         and not final["replay_mismatches"],"input audit discrepancy")
    need(all(final["counts"][k]==v for k,v in gate["audit"]["counts"].items()),"changed physical comparison")
    out.mkdir(parents=True,exist_ok=False)
    rt.write_table(out/"teachers.csv",stream_rows)
    rt.write_table(out/"models.csv",model_rows)
    payload=json.dumps(logs,separators=(",",":"),sort_keys=True,allow_nan=False).encode()
    (out/"attempts.json.gz").write_bytes(gzip.compress(payload,mtime=0))
    files={p.name:cm.sha(p) for p in out.iterdir()}
    plan.prior.create(out/"audit.json",dict(checked=plan.prior.now(),review=rev,training=TRAIN,
             physical=fit.AUDIT,scope="closed training only",files=files,coverage=coverage,report=final,
             jobs=len(logs),attempts=sum(len(q["attempts"]) for q in logs),
             timed_seconds=sum(a.get("seconds",0.) for q in logs for a in q["attempts"]),
             missing_timers=sum("seconds" not in a for q in logs for a in q["attempts"])))
    print("verified",len(stream_rows),len(model_rows),coverage,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    options=parser.parse_args()
    torch.set_num_threads(1)
    run(options.out,options.workers)
