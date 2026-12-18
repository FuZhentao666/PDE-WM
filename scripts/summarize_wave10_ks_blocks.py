"""Summarize the 32 independent KS blocks. Keep all alarms and strict conjunctions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import product
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import export_wave10_ks_blocks as release
from scripts.export_wave10_ks_blocks import DEST, require, ex, plan
from pde_wm.wave10 import replication as rep
from pde_wm.wave10.common import ident, METHODS
from pde_wm.wave10.records import timed_flag
from pde_wm.wave10.study import write_csv, write_gz
from pde_wm.wave10.telemetry import CHECKS, MODULES
from pde_wm.wave10_batch_stats import aggregate, complete_mean, path_metrics, paired_metrics, BOOTSTRAP, DEFAULT_SEED

FAMILY, POOLED = 32, 187
EXPECTED = tuple(d for d,t in plan.BLOCKS)
CONTROLS = tuple(ex.controllers())
FEEDBACK = {ex.panel.arm_id(v):v[0] for v in ex.FEEDBACK}
DIRECTIONS = tuple(product(ex.MODELS,ex.OBJECTIVES))
SIMPLE = ("zero", *FEEDBACK.values())


def key(m,a,u,q=-4,r=None):
    return ex.name((m,a,u,q,q if r is None else r))


def ordinary(q=-4,r=None):
    return key("linear","kf","adaptive",q,r)


def matches():
    """Directed descriptive contrasts. No additional hypothesis tests."""
    seen = set()
    def add(x,y):
        if x != y and (x,y) not in seen and (y,x) not in seen:
            seen.add((x,y))
            yield x,y
    for x in (*SIMPLE[1:],*map(ex.name,CONTROLS)):
        yield from add(x,"zero")
    for m,a in DIRECTIONS:
        for q in (-4,-3):
            w,c = (key(m,a,x,q) for x in ("whole","carry"))
            yield from add(c,w)
            for x in (w,c):
                yield from add("fir",x)
                yield from add(a,x)
                yield from add(x,key(m,"kf","adaptive",q))
            for v in ("whole","carry"):
                x = key(m,a,v,q)
                yield from add(x,key("linear",a,v,q))
                yield from add(x,key(m,a,v,-4))
                yield from add(x,key(m,"state",v,q))
        for u in ("zero","shadow","reflect","oracle"):
            x = key(m,a,u)
            yield from add(x,key(m,a,"whole"))
            yield from add(x,key(m,a,"carry"))
            yield from add("fir",x)
        if m=="linear":
            x = key(m,a,"carry",-3,-4)
            for y in (key(m,a,"whole",-3),key(m,a,"carry"),key(m,a,"carry",-3)):
                yield from add(x,y)
    for q in (-3,1):
        for x,y in ((ordinary(q),ordinary(q,-4)),(ordinary(q),ordinary()),(ordinary(q,-4),ordinary())):
            yield from add(x,y)
    for i,x in enumerate(SIMPLE[1:]):
        for y in SIMPLE[1:i+1]:
            yield from add(x,y)
        yield from add(x,ordinary())
        yield from add(x,ordinary(1))


def check_inputs(d,batch):
    unique = {}
    def single(tag):
        a, = [r for r in batch if r["configuration"]["phase"]==tag]
        return a
    draw = single("draw")["metrics"]
    z = single("prepare")["metrics"]
    b = z["inputs"]
    a = z["original"]
    t = dict(plan.BLOCKS)[d]
    pid = ident(dict(inputs=b["input_id"],zero=b["zero_id"],dt=b["dt"],param=None,idx=[0,ex.N],H=ex.H))
    require(b["hashes"]["initial"]==draw["initial_id"]["test_id"] and b["input_id"]==ident(b["hashes"])
            and b["eval_seed"]==740000+d and b["n"]==ex.N and b["horizon"]==ex.H
            and a["dataset_sha256"]==draw["actual_sha256"] and a["split_id"]==draw["hashes"]["train_100"]
            and a["anchor_id"]==z["fits"]["-4"]["anchor_id"],"Unmatched initial states, inputs or training")
    fits,obs,streams,learners,posts = {},{},{},[],{}
    for row in batch:
        c,m = row["configuration"],row["metrics"]
        stage = c["phase"]
        require(c["ds"]==d and c["label"]==t, "Incorrect pair")
        if stage=="train":
            method,q = c["method"],c["power"]
            hist = row["training_curve"]
            best = min(hist,key=lambda x:x["val_loss"])
            require([s["epoch"] for s in hist]==list(range(0,c["epochs"]+1,5))
                    and all(math.isfinite(s["val_loss"]) for s in hist) and m["best_epoch"]==best["epoch"]
                    and m["best_val_loss"]==best["val_loss"] and m["anchor_id"]==z["fits"][str(q)]["anchor_id"]
                    and m["split_id"]==a["split_id"] and m["method"]==METHODS[method]
                    and m["seed"]==c["seed"] and m["train_stream_seed"]==50000+c["seed"]
                    and m["dataset_seed"]==d and m["epochs"]==c["epochs"], "Changed training or selection")
            fits[method,q] = m
            learners.append(dict(dataset=d,label=t,model=method,power=q,epoch=m["best_epoch"],loss=m["best_val_loss"]))
        if stage=="teach":
            require(m["split"]=="train_100" and m["anchor_id"]==a["anchor_id"] and m["n"]==256
                    and m["horizon"]==192 and m["ds"]==d,"Mismatched continuation data")
            streams[c["shard"]] = m["stream_id"]
        if stage in ("observer","fir"):
            require(m["anchor_id"]==a["anchor_id"] and m["stream_id"]==ident([streams[j] for j in range(8)])
                    and m["coverage"]=="extended" and m["ds"]==d and m["seed"]==c["seed"]
                    and m["objective"]==c["objective"] and m["sensors"]=="default" and m["state_id"]
                    and (m["deterministic"] if stage=="fir" else m["updates"]==800), "Unmatched observer")
            obs[c["objective"]] = m
    require(len(learners)==len(fits)==9 and len(streams)==8 and len(obs)==4,"Incomplete training")
    panel = single("feedback")["metrics"]
    require(panel["zero_id"]==b["zero_id"] and panel["input_id"]==b["input_id"] and
            panel["observer"]=={k:obs[v] for k,v in FEEDBACK.items()} and
            set(panel["rows"])=={"zero",*FEEDBACK}, "Unmatched direct policies")
    arms = {FEEDBACK.get(k,k):m for k,m in panel["rows"].items()}
    deriv = single("derivative")
    ref = deriv["mixed"]
    require(deriv["metrics"]["fits"]=={k:v["anchor_id"] for k,v in z["fits"].items()} and
            deriv["metrics"]["pair_id"]==pid and deriv["metrics"]["inputs"]==b["input_id"], "Derivative pairing")
    true = np.asarray(ref["physical_gradient"],dtype=float)
    require(true.shape==(ex.N,48) and np.isfinite(true).all(), "Physical gradients")
    gradients = {}
    for row in batch:
        c,m = row["configuration"],row["metrics"]
        if c["phase"]!="eval":
            continue
        method,obj,v,q,r = c["arm"]
        name = ex.name(c["arm"])
        p = m["proof"]
        require(p["first_y"]==unique.setdefault("obs",p["first_y"]) and name not in arms,"First measurement or ID")
        if method=="dmdc":
            require(p["classical"]==z["dmdc"], "Mismatched LQR")
        else:
            require(p["prior"]==fits[method,r]["state_id"] and p["planning"]==fits[method,q]["state_id"]
                    and p["prior_anchor"]==fits[method,r]["anchor_id"] and p["planning_anchor"]==fits[method,q]["anchor_id"]
                    and p["selected_epoch"]==fits[method,r]["best_epoch"] and
                    p["filter_id"]==unique.setdefault((method,r),p["filter_id"]), "Changed checkpoint")
        if obj in ex.OBJECTIVES:
            signature = p["first_readout"],p["first_raw"]
            require(p["observer"]==obs[obj]["state_id"] and p["stream"]==obs[obj]["stream_id"]
                    and signature==unique.setdefault(obj,signature), "Learned estimate changed at first frame")
            if v=="whole":
                post = row["validation"]["first_post"]
                require(post==p["first_raw"]==posts.setdefault(obj,post),"Incorrect whole posterior")
        if "gradient" in row:
            g = np.asarray(row["gradient"],dtype=float)
            require(g.shape==true.shape, "Gradient shape")
            gradients[name] = complete_mean(((g-true)**2).sum(axis=1))
        arms[name] = m
    require(set(arms)=={*SIMPLE,*map(ex.name,CONTROLS)} and len(gradients)==4, "Missing policies")
    for name,m in arms.items():
        validate_arm(name,m,arms["zero"],pid,b)
    return arms,gradients,learners,z,ref


def onset(v):
    values = np.asarray(v)
    require(values.shape==(ex.N,) and values.dtype.kind in "iu" and
            np.all((values==-1)|((values>=1)&(values<=ex.H))),"Invalid event times")
    return np.where(values==-1,ex.H+1,values)


def validate_arm(name,m,reference,pid,b):
    require(m["n"]==ex.N and m["horizon"]==ex.H and m["offset"]==0 and
            (m["period"],m["pde_dt"],m["pde_substeps"])==(b["period"],b["dt"],b["substeps"]) and
            m["pair_id"]==pid and m["input_id"]==b["input_id"] and m["evaluation_seed"]==b["eval_seed"]
            and set(m["by_horizon"])==set(map(str,CHECKS)), "Input identity or clock")
    first = onset(m["first_nonfinite"])
    codes = np.asarray(m["first_module"])
    require(codes.shape==(ex.N,) and (codes>=0).all() and (codes<len(MODULES)).all() and
            np.array_equal(codes==0,first>ex.H) and Counter(MODULES[k] for k in codes)==m["module_counts"],
            "Changed event labels")
    onset(m["first_physical"])
    require((m["first_latent"] is None)==(name=="zero"), "Unmonitored policy")
    if name!="zero":
        latent = onset(m["first_latent"])
    if name not in SIMPLE:
        union = onset(m["first_filter"])
        if m["first_observer"] is not None:
            union = np.minimum(union,onset(m["first_observer"]))
        require(np.array_equal(union,latent) and len(m["first_rel_l2"])==len(m["path_rel_l2"])==ex.N,
                "Latent alarm or field denominator")
    last = np.zeros(ex.N)
    for h in CHECKS:
        row = m["by_horizon"][str(h)]
        ref = reference["by_horizon"][str(h)]
        require(row["n"]==ex.N and row["zero_cost"]==ref["raw_cost"] and
                all(len(row[k])==ex.N for k in ("raw_cost","state_cost","action_cost","gain","zero_cost"))
                and row["physical_failures"]==int(timed_flag(m["first_physical"],h).sum())
                and row["latent_failures"]==(int((latent<=h).sum()) if name!="zero" else None),
                "Unpaired trajectory, alarm or untreated path")
        cost,state,effort = (np.asarray(row[k],float) for k in ("raw_cost","state_cost","action_cost"))
        valid = np.isfinite(cost)
        limit = 0. if name=="zero" else (.6 if name in SIMPLE else 1.2)
        require(np.all(cost[valid]>=last[valid]) and np.all(state[valid]>=0) and np.all(effort[valid]>=0)
                and np.all(effort[valid]<=.01*h*limit**2+1.e-5)
                and np.allclose(cost[valid],(state+effort)[valid],rtol=6.e-5,atol=1.e-7),
                "Cumulative physical costs or control limits")
        last = cost


def result(m,h,gradient=None):
    row = m["by_horizon"][str(h)]
    latent = timed_flag(m["first_latent"],h) if m["first_latent"] is not None else None
    out = path_metrics(row["raw_cost"],row["zero_cost"],state=row["state_cost"],effort=row["action_cost"],
                       physical=timed_flag(m["first_physical"],h),numerical=timed_flag(m["first_nonfinite"],h),
                       latent=latent)
    info = out["metrics"]
    info["negative"] = float((out["gain"]<0).mean()) if info["gain"] is not None else None
    if h==ex.H:
        info["first"] = complete_mean(m.get("first_rel_l2"))
        info["history"] = complete_mean(m.get("path_rel_l2"))
        info["gradient"] = gradient
        info["saturation"] = m.get("saturation")
        info["action_norm"] = m.get("action_norm")
        info["action_change"] = m.get("action_change")
        for field in ("filter","observer"):
            v = m.get("first_"+field)
            info[field] = float(timed_flag(v,h).mean()) if v is not None else None
    return out


def difference(u,v):
    return u-v if u is not None and v is not None else None


def compare(x,y,h):
    answer = paired_metrics(x,y)
    if h==ex.H:
        for field in ("first","history","gradient"):
            answer[field+"_change"] = difference(x["metrics"][field],y["metrics"][field])
    return answer


def counted(name,m):
    for measure in ("nonfinite","physical","latent","filter","observer"):
        v = m.get("first_"+measure)
        if v is not None:
            a = onset(v)
            for k,n in sorted(Counter(a.tolist()).items()):
                yield dict(arm=name,alarm=measure,step=k if k<=ex.H else -1,count=n)


def events(d,t,bank):
    """Margins are oriented so a legal block wins iff every margin > 0."""
    def joint(event,model,observer,variant,names,requirements):
        alarms = int(np.logical_or.reduce([bank[k]["failure"] for k in ("zero",*names)]).sum())
        valid = all(x is not None and math.isfinite(x) for x in requirements)
        labels = [*requirements,*([None]*(4-len(requirements)))]
        return dict(dataset=d,label=t,event=event,model=model,observer=observer,variant=variant,
                    alarms=alarms,finite=int(valid),**{f"margin{j+1}":x for j,x in enumerate(labels)},
                    win=int(not alarms and valid and min(requirements)>0))
    def diff(a,b,k="gain"):
        if k=="gain":
            v = bank[a]["gain"]-bank[b]["gain"]
            return math.fsum(v.tolist())/len(v) if np.isfinite(v).all() else None
        return difference(bank[a]["metrics"][k],bank[b]["metrics"][k])
    def smaller(a,b):
        return difference(a,abs(b) if b is not None else None)
    for m,a in DIRECTIONS:
        w,c = key(m,a,"whole"),key(m,a,"carry")
        for variant in ("carry","zero"):
            x = key(m,a,variant)
            yield joint("reversal",m,a,variant,(x,w),[diff(x,w,k) for k in ("gain","first","history")])
        w3,c3 = key(m,a,"whole",-3),key(m,a,"carry",-3)
        delta = diff(c,w)
        yield joint("refit",m,a,"joint",(w,c,w3,c3),[delta,smaller(delta,diff(c3,w3)),diff(w3,w)])
        if m=="linear":
            p3 = key(m,a,"carry",-3,-4)
            yield joint("planning",m,a,"only",(w,c,w3,p3),
                        [delta,smaller(delta,diff(p3,w3)),diff(w,w3,"gradient")])
    for a,v in product(ex.OBJECTIVES,("carry","oracle")):
        others = [key(m,a,v) for m in ex.MODELS]
        yield joint("fir","all",a,v,["fir",*others],[diff("fir",x) for x in others])
    for v,x in (("joint",ordinary(1)),("only",ordinary(1,-4))):
        yield joint("recursive","linear","kf",v,(x,ordinary()),[diff(x,"zero"),diff(x,ordinary())])


TAGS = ("event","model","observer","variant")


def decisions(votes):
    groups = defaultdict(dict)
    for v in votes:
        g = groups[tuple(v[k] for k in TAGS)]
        require(v["dataset"] not in g and (v["dataset"],v["label"]) in plan.BLOCKS, "Repeated block")
        g[v["dataset"]] = v
    require(Counter(k[0] for k in groups)==dict(reversal=16,refit=8,planning=2,fir=4,recursive=2),
            "Family changed")
    for tag,g in sorted(groups.items()):
        require(set(g)==set(EXPECTED),"Missing block")
        w = sum(v["win"] for v in g.values())
        p = rep.binom_tail(w,len(g))
        row = dict(zip(TAGS,tag),wins=w,blocks=len(g),alarmed_blocks=sum(v["alarms"]>0 for v in g.values()),
                   raw_p=p,adjusted=min(1.,FAMILY*p),pooled=min(1.,POOLED*p),
                   simultaneous_lower=rep.lower_bound(w,len(g),family=FAMILY),
                   pooled_lower=rep.lower_bound(w,len(g),family=POOLED),
                   passes=int(FAMILY*p<=.05),passes_pooled=int(POOLED*p<=.05))
        require(row["passes"]==(w>=25) and row["passes_pooled"]==(w>=27),"Decision threshold changed")
        yield row


def sensitivity(d,t,z,ref):
    validation = np.asarray(ref["checks"],float)
    require(validation.shape==(ex.N,2) and
            np.allclose(validation[:,0],validation[:,1],atol=2.e-6,rtol=1.e-4), "Finite difference check")
    for q in (-4,-3,1):
        base = z["fits"][str(q)]
        fit = {k:v for k,v in base.items() if k not in ("anchor_id","response_hash")}
        mech = {k:complete_mean(v) for k,v in ref["sensitivity"][str(q)].items()}
        require(math.isclose(mech["anchor_norm"],fit["response_norm"],rel_tol=1.e-9)
                and math.isclose(mech["anchor_fraction"],fit["outside"],rel_tol=1.e-9),"Mixed response mismatch")
        yield dict(dataset=d,label=t,power=q,**fit,**mech,
                   max_fd=float(np.abs(validation[:,0]-validation[:,1]).max()))


def directional(d,t,row):
    """Check Pythagoras in the input space and polarization in the output space."""
    x = row["directional"]
    values = {k:np.asarray(v,float) for k,v in x.items()}
    check_keys = {a+"_"+b for a,b in product(("full","inside","outside"),("state","linear","physical","gap","dot"))}
    require(set(values)==check_keys and all(v.shape==(ex.N,) for v in values.values()),"Directional statistics")
    compare = lambda x,y:np.allclose(x,y,atol=1.e-9,rtol=1.e-8,equal_nan=True)
    require(compare(values["full_state"],values["inside_state"]+values["outside_state"]),"Projection energy")
    for domain in ("full_","inside_","outside_"):
        require(compare(values[domain+"gap"],values[domain+"linear"]+values[domain+"physical"]-2*values[domain+"dot"]),
                "Response polarization")
    result = {k:complete_mean(v) for k,v in sorted(values.items())}
    for name in ("linear","physical","gap"):
        result[name+"_cross"] = complete_mean(values["full_"+name]-values["inside_"+name]-values["outside_"+name])
    return dict(dataset=d,label=t,arm=ex.name(row["configuration"]["arm"]),**result)


def summarize(blocks,out,B=BOOTSTRAP):
    visits,seen,signs,alarms,learners,mechanism = Counter(),set(),[],[],[],[]
    validation = Counter()
    results,paired,weighted = [],[],[]
    pairs = list(matches())
    for d,batch in blocks:
        require(d not in seen and len(batch)==103,"Duplicated or incomplete block")
        t = dict(plan.BLOCKS)[d]
        seen.add(d)
        for row in batch:
            visits[row["configuration"]["phase"]] += 1
            validation["attempts"] += len(row["earlier_attempts"])
            for k in ("steps","plans"):
                validation[k] += row.get("validation",{}).get(k,0)
        arms,grad,fits,z,ref = check_inputs(d,batch)
        learners.extend(fits)
        mechanism.extend(sensitivity(d,t,z,ref))
        weighted.extend(directional(d,t,row) for row in batch if "directional" in row)
        for x,m in arms.items():
            alarms.extend(dict(dataset=d,label=t,**v) for v in counted(x,m))
        for h in CHECKS:
            tag = dict(dataset=d,label=t,horizon=h)
            bank = {k:result(v,h,grad.get(k)) for k,v in arms.items()}
            results.extend(dict(**tag,arm=k,**v["metrics"]) for k,v in bank.items())
            paired.extend(dict(**tag,first=x,second=y,**compare(bank[x],bank[y],h)) for x,y in pairs)
            if h==ex.H:
                signs.extend(events(d,t,bank))
        print("Validated independent KS block",d,flush=True)
    require(seen==set(EXPECTED) and visits==dict(draw=32,prepare=32,train=288,teach=256,observer=96,
            fir=32,derivative=32,feedback=32,eval=2496), "Incomplete study")
    tests = list(decisions(signs))
    out.mkdir(exist_ok=True,parents=True)
    tables = {}
    for name,source,labels in (("policy",results,("horizon","arm")),("paired",paired,("horizon","first","second")),
                               ("fits",learners,("model","power")),("response",mechanism,("power",)),
                               ("directional",weighted,("arm",))):
        fields = list(source[-1])[2+len(labels):]
        # Aggregate full-path diagnostics only at H500. Leave non-applicable entries blank.
        records = []
        for keys in dict.fromkeys(tuple(x.keys()) for x in source):
            bucket = [x for x in source if tuple(x.keys())==keys]
            records.extend(aggregate(bucket,labels,EXPECTED,[k for k in fields if k in keys],B=B))
        tables[name] = records
        write_csv(out/(name+"_blocks.csv"), [{k:x.get(k) for k in source[-1]} for x in source])
        write_csv(out/(name+".csv"),records)
    write_csv(out/"first_alarm.csv",alarms)
    write_csv(out/"events.csv",signs)
    write_csv(out/"sign_tests.csv",tests)
    info = dict(jobs=sum(visits.values()),phases=dict(visits),blocks=len(seen),starts=ex.N*len(seen),
                policies=len(arms),pairs=len(pairs),directions=len(tests),votes=len(signs),**validation,
                B=B,seed=DEFAULT_SEED)
    write_gz(out/"summary.json.gz",dict(validation=info,events=ident(signs),tests=tests,**tables))
    print(info)
    for r in tests:
        print(*(r[k] for k in (*TAGS,"wins","adjusted")))
    return info


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=DEST)
    p.add_argument("--out",type=Path,default=DEST)
    args = p.parse_args()
    summarize(release.records(args.folder),args.out)
