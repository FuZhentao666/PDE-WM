"""Offline checks for changes to actuator support and sensor sites. No GPU model code."""
from collections import defaultdict
from pathlib import Path
import argparse
import gzip
import json
import numpy as np

if __package__:
    from . import risk_tables as rt
    from . import risk_registration as reg
    from . import risk_work as work
else:
    import risk_tables as rt
    import risk_registration as reg
    import risk_work as work


SIZES={"signaltrial":6,"signals":144,"modeltrial":8,"models":24,"pairtrial":8,"paired":96}
STAGES={"signals":"6e609cd4cb9809328cabc255006695e36e97c78b",
        "models":"9dab952a5bec0b6243c17d3361ead1fa34369c2a",
        "paired":"338d339d569cbe7f95cc035f4e1797de83f81649"}
KEYS=("base","layout","single","mixed")
TYPES=("frozen","geometry","trained","fir")


def baseline(job):
    c=job["config"]
    return (c["env"],c["fit"],c["variant"])


def dependencies(obj):
    index={}
    teachers={}
    fits=set()
    for name,n in SIZES.items():
        group=obj[name]
        jobs=group["jobs"]
        rt.require(len(jobs)==n and any(v.split()[0]=="0" for v in group["exits"].values()),"incomplete panel")
        def read(ref):
            key=ref["group"],ref["job"]
            info,a=index[key]
            rt.require(a["attempt"]==ref["attempt"] and a["git"]==ref["revision"]
                       and ref["digest"]==a["records"] and ref["config"]==a["configuration"]
                       and ref["summary"]==a["summary"],"upstream change")
            return info
        for j,v in enumerate(jobs):
            m=v["info"]
            c=m["config"]
            stage=c["stage"]
            rt.require(group["revision"]==STAGES[stage],"unexpected source")
            work.check_attempt(dict(v,config=c),group["revision"])
            a=v["attempts"][-1]
            rt.require(a["parent_exit"]["pid"]==a["pid"] and a["parent_exit"]["code"]==0 and
                       v["job"]==f"{name}_{j:04d}_{a['configuration'][:10]}","worker termination or order")
            rt.require(c["role"]=="geometry_development" and c["fit"] in range(3) and c["backend"]=="cpu"
                       and c["env"] in rt.ENV and c["variant"] in KEYS,"unexpected experiment")
            env,i,var=c["env"],c["fit"],c["variant"]
            rt.require((c["ds"],c["seed"])==(511013+137*i,601+2*i),"unexpected fit seeds")
            pilot=name.endswith("trial")
            if stage=="signals":
                proof=m["proof"]
                rt.require(reg.digest(proof["inputs"])==proof["source"],"teacher input fingerprint")
                key=name,env,i,c["shard"]
                rt.require(teachers.setdefault(key,proof)==proof and var!="layout","unmatched teacher")
            elif stage=="models":
                rt.require(c["updates"]==(4 if pilot else 800) and len(c["shards"])==(1 if pilot else 8)
                           and len(m["teacher"])==len(c["shards"]),"optimizer or shard count")
                for b,(origin,expected) in enumerate(zip(c["shards"],m["teacher"],strict=True)):
                    teacher=read(origin)
                    source=teacher["config"]
                    rt.require(source["shard"]==b and source["variant"]==("base" if var=="layout" else var)
                               and env==source["env"] and i==source["fit"] and
                               teacher["proof"]["source"]==expected["source"] and
                               reg.digest(teacher["fields"])==expected["input_id"],"wrong labels")
                rt.require((name,env,i,var) not in fits,"duplicate fit")
                fits.add((name,env,i,var))
            else:
                for tag in ("base","matched"):
                    model=read(c[tag])
                    source=model["config"]
                    rt.require((source["env"],source["fit"],source["variant"])==(env,i,"base" if tag=="base" else var)
                               and source["updates"]==(4 if pilot else 800)
                               and model["identity"]==m["training"][tag]["identity"] and
                               reg.digest(model["hashes"])==m["training"][tag]["weights"],"mismatched weights")
                rt.require(m["training"]["base"]["inputs"]==m["training"]["matched"]["inputs"],"unpaired training")
            index[name,v["job"]]=m,a
    rt.require(len(teachers)==50 and len(fits)==32,"incomplete teachers or models")
    return index


def ledger(root,m):
    p=Path(root)/"transfer"/"ledger.json.gz"
    obj=json.loads(gzip.decompress(p.read_bytes()))
    rt.require(reg.digest(obj)==m["ledger_sha"] and set(obj)==set(SIZES),"work receipt")
    index=dependencies(obj)
    for j in m["jobs"]:
        q,a=index["paired",j["job"]]
        rt.require(a["records"]==j["records"] and all(q[k]==v for k,v in j.items() if k not in ("job","records")),
                   "outcome or design change")
    return obj


def work_rows(obj):
    for name,group in obj.items():
        for v in group["jobs"]:
            m=v["info"]
            c=m["config"]
            t=m.get("times",{})
            yield dict(group=name,job=v["job"],env=c["env"],variant=c["variant"],fit=c["fit"],seed=c["seed"],
                       shard=c.get("shard"),start=c.get("start"),attempts=len(v["attempts"]),
                       process_seconds=sum(a["seconds"] for a in v["attempts"]),n=c["n"],h=c["horizon"],
                       contrast=t.get("contrast"),fir=t.get("fir"),rebuild=t.get("map"),
                       usable=m.get("valid",m.get("n_valid")),teacher_failures=m.get("invalid"),
                       teacher_alarms=m.get("alarm"),gram_error=m.get("gram_roundoff"),
                       readout_error=m.get("readout_roundoff"),periods=m.get("check",{}).get("periods"))


def check_origins(root,m):
    ref={}
    for name in ("factors","modes"):
        parent=json.loads((Path(root)/name/"manifest.json").read_bytes())
        for job in parent["jobs"]:
            ref[baseline(job)]=job
    matches={}
    cases=set()
    for job in m["jobs"]:
        env,i,v=baseline(job)
        c=job["config"]
        old=ref[env,i,v]
        rt.require(old["fit"]==[c["ds"],c["seed"]] and job["input_id"]==old["inputs"] and
                   old["solver"]==job["solver"] and all(c[k]==old["config"][k] for k in ("initial","noise")),
                   "different parent")
        rt.require(all(job["observed"][k]==old["hashes"][k] for k in ("sites","antenna","readout")),
                   "geometry labels")
        rt.require(c["n"]==len(job["starts"])==len(job["projected"])==16 and c["horizon"]==500
                   and c["start"] in (0,16,32,48) and c["bank_n"]==64 and c["bank_horizon"]==500,
                   "changed selection")
        key=env,i,c["start"]
        row=job["starts"],job["projected"],job["observed"]["noise"],job["observed"]["force"]
        rt.require(matches.setdefault(key,row)==row and (key,v) not in cases,"unpaired initial values")
        cases.add((key,v))
    rt.require(len(cases)==96 and len(matches)==24 and
               len({z for cell in matches.values() for z in cell[0]})==384,"missing or repeated inputs")


def organize(m,x):
    sets=defaultdict(list)
    rt.require(len(m["roster"])==672 and x["gain"].shape==(672,5,16) and m["periods"]==8832000,
               "study size")
    for j,r in enumerate(m["roster"]):
        job=m["jobs"][r["index"]]
        c=job["config"]
        arm=r["arm"]
        rules=TYPES if c["variant"]!="base" else ("frozen","fir")
        rt.require(tuple(c["arms"])==rules and arm in rules and r["policy"] in ("raw","checked"),"method list")
        sets[c["env"],c["variant"],arm,r["policy"]].append((c["fit"],c["start"],j))
    rt.require(len(sets)==56,"missing methods")
    return sets


def diagnostics(x,idx,valid):
    def grab(k):
        return x[k][idx].reshape(-1)
    def sample_mean(z):
        return z.mean() if valid and np.isfinite(z).all() else None
    d=x["direction0"][idx].reshape(-1,8)
    u=x["truth0"][idx].reshape(-1,8)
    err=((u-d)**2).mean(1)
    dot=(u*d).sum(-1)
    angle_missing=(np.linalg.norm(d,axis=-1)*np.linalg.norm(u,axis=-1)==0)|~np.isfinite(dot)
    intervals=grab("selector_ms")
    assert len(intervals)==6000
    q=dict(first_mse=err.mean() if np.isfinite(err).all() else None,
           first_opposed=int(((dot<0)&~angle_missing).sum()),first_undefined=int(angle_missing.sum()),
           first_estimate_rms=np.sqrt((d*d).mean()),first_truth_rms=np.sqrt((u*u).mean()),
           all_mse=sample_mean(grab("mse")),readout_rms=np.sqrt((grab("readout_rms")**2).mean()),
           proposed_rms=np.sqrt((grab("proposed_rms")**2).mean()),accepted=int(grab("accepted").sum()),
           opposed=int(grab("opposed").sum()),undefined=int(grab("undefined").sum()),
           cap_rate=grab("saturated").sum()/(192*500*8),selection_median_ms=np.median(intervals),
           selection_p95_ms=np.quantile(intervals,.95))
    return q,err.reshape(3,64),u


def contrast(a,b,weights):
    result={}
    for k,key in (("gain","gain"),("cost","paid"),("error","first_mse")):
        x,y=a[k],b[k]
        rt.require(x.shape==y.shape==(3,64),"paired block size")
        with np.errstate(invalid="ignore"):
            diff=x-y
        ok=np.isfinite(diff)
        n=int(ok.sum())
        effect,lo,hi=rt.interval(diff.mean(1),weights)
        result.update({key:effect,key+"_lo":lo,key+"_hi":hi,key+"_invalid":192-n,
                       key+"_higher":int(((diff>0)&ok).sum()),key+"_lower":int(((diff<0)&ok).sum()),
                       key+"_tied":int(((diff==0)&ok).sum())})
        for i,row in enumerate(diff):
            result[key+"_fit_"+str(i)]=row.mean() if np.isfinite(row).all() else None
    return result


def extract(m,x):
    summaries,details,checks=[],[],[]
    bank={}
    refs={}
    truth={}
    for key,items in organize(m,x).items():
        env,v,arm,policy=key
        items=sorted(items)
        rt.require([(i,s) for i,s,_ in items]==[(i,s) for i in range(3) for s in range(0,64,16)],
                   "partial blocks")
        idx=np.array([k for _,_,k in items])
        name=dict(env=env,variant=v,arm=arm,policy=policy)
        chosen=x["accepted"][idx]
        rt.require(((chosen>=0)&(chosen<=500)).all() and
                   np.all(chosen>=x["nonzero"][idx,-1]) and (policy!="raw" or (chosen==500).all()),
                   "inconsistent acceptance")
        ref=x["zero"][idx]
        same=refs.setdefault(env,ref)
        np.testing.assert_allclose(ref,same,atol=2.e-8,rtol=2.e-10,equal_nan=True)
        for j,h in enumerate(rt.ENDS):
            row=rt.evaluate(lambda k:x[k][idx,j],h)
            rt.require(row["n"]==192,"wrong count")
            summaries.append(dict(name,h=h,**row))
            for i in range(3):
                b=rt.evaluate(lambda k:x[k][idx[4*i:4*i+4],j],h)
                details.append(dict(name,fit=i,h=h,**b))
        q,err,u=diagnostics(x,idx,row["invalid"]==0)
        np.testing.assert_allclose(truth.setdefault((env,v),u),u,rtol=2.e-5,atol=2.e-6,equal_nan=True)
        checks.append(dict(name,**q))
        cost=np.where(x["invalid_numerator"][idx,-1],np.nan,x["cost"][idx,-1])
        bank[key]=dict(gain=x["gain"][idx,-1].reshape(3,64),cost=cost.reshape(3,64),error=err,
                       d=x["direction0"][idx],timing=x["selector_ms"][idx])
    for (env,v,arm,policy),a in bank.items():
        if policy=="raw":
            b=bank[env,v,arm,"checked"]
            for k in ("d","error","timing"):
                np.testing.assert_allclose(a[k],b[k],atol=2.e-6,rtol=2.e-5,equal_nan=True)
            if v in ("mixed","single") and arm=="frozen":
                np.testing.assert_allclose(a["d"],bank[env,"base",arm,policy]["d"],
                                           atol=2.e-6,rtol=2.e-5,equal_nan=True)
    for env in rt.ENV:
        np.testing.assert_allclose(truth[env,"layout"],truth[env,"base"],atol=2.e-6,rtol=2.e-5,equal_nan=True)
    return summaries,details,checks,bank


def contrasts(bank):
    for t,env in enumerate(rt.ENV):
        w=rt.weights(3,441607+t)
        for v in KEYS:
            rules=TYPES if v!="base" else ("frozen","fir")
            pairs=[("fir","frozen")] if v=="base" else [
                ("geometry","frozen"),("trained","frozen"),("trained","geometry"),("trained","fir")]
            for p in ("raw","checked"):
                for a,b in pairs:
                    result=contrast(bank[env,v,a,p],bank[env,v,b,p],w)
                    yield dict(env=env,variant=v,first=p+"_"+a,second=p+"_"+b,**result)
            for a in rules:
                result=contrast(bank[env,v,a,"checked"],bank[env,v,a,"raw"],w)
                yield dict(env=env,variant=v,first="checked_"+a,second="raw_"+a,**result)


def run(root,out):
    m,x=rt.panel(root,"transfer")
    obj=ledger(root,m)
    check_origins(root,m)
    outcomes,details,checks,bank=extract(m,x)
    for label,table in (("endpoints",outcomes),("fits",details),("geometry",checks),("differences",contrasts(bank)),
                        ("times",work_rows(obj))):
        rows=list(table)
        rt.write_table(Path(out)/("transfer_"+label+".csv"),rows)
        print(label,len(rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.root,args.out)
