"""Close the entire external roster before opening any controlled paths.

The public records contain all starts, both reward clocks and first alarms.
Private branch arrays are read here but are unnecessary for block resampling.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_cg_veto as ex
from pde_wm.wave10.common import hashes, ident, load, sha, tensor_id
from pde_wm.wave10.study import read_gz, write_gz
from scripts import run_wave10_cg_overlap as reg
from scripts.export_wave10_phase import read, require, raw, open_gzip
from scripts.export_wave10_poles import validate, record

ORIGIN = ("2b68b2393e870ee4ba74ea11b99f57a22aef0783",
          "acd56a95c342509b747ac23c5300cb80dab436594a4c821a39cce4355024c3b3")
BANK = "0a4c1e0c88194dce0d89ceddb1f6a2ded8d323a329fed3a5ebf3ddefbb9f7414"
PLAN = "8a03829746a586aabaa43e40b3068fef507182ec8b1de133d606127a244b1f33"
DEST = ROOT/"results/wave10_archive/cg_veto"
RULES = ("zero","raw","project","native")
ENDS = (20,100)
TRACE = {"pre","proposal","action","proposed","free","paid_native","free_native","field",
         "native","monitor","chose","bad_proposal","bad_free","available","physical","latent",
         "module","sample"}


def registry():
    proof = read(reg.PINS)
    cfg = list(ex.recipes())
    strict = read(reg.strict.PINS)
    require((proof["git_commit"],proof["source_sha256"])==ORIGIN and strict==proof["strict_lock"]
            and strict["config_sha256"]==proof["config_sha256"]==ident(cfg)==PLAN
            and proof["plan_id"]==ident(ex.design())==strict["plan_id"]
            and proof["protocol_sha256"]==ex.design()["document"]
            and proof["audit_sha256"]==ex.prior.previous.lf_digest(reg.NOTE)
            and proof["expected_links"]==ident(reg.LINKS)
            and proof["jobs"]==len(cfg)==len({c["experiment_id"] for c in cfg})==576,
            "Changed external registration")
    return {e:[c for c in cfg if c["env"]==e] for e in ex.TASKS},proof


def check_bank(receipt,parent):
    """Reconstruct the complete input linkage without loading historical responses as new data."""
    book = receipt["study"]
    require(receipt["id"]==ident(book)==BANK and receipt["lock"]==read(reg.PINS)
            and book["plan"]==ident(ex.design()) and book["parent"]==sha(parent/"manifest.json")
            and book["historically_disjoint"] is False and len(book["roster"])==96,
            "Changed native preflight")
    old,banks,policies = ex.records(parent)
    past,reset,streams = ex.history(old,banks)
    require(len(reset)==book["old"]==47808,"Wrong historical reset count")
    current = {env:{"f32":set(),"f64":set()} for env in ex.TASKS}
    collisions,seen = [],set()
    for i,(ds,_,bank) in enumerate(ex.design()["assignments"]):
        for env in ex.TASKS:
            slot = book["roster"][f"{env}_{ds}"]
            ids,_,obs = ex.cg._seeds(env,bank,"test",256)
            inputs = slot["inputs"]
            require(slot["bank"]==bank and slot["obs"]==obs and inputs["reset_seeds"]==tensor_id(ids)
                    and inputs["C"]==banks[env,ds]["test"]["C"] and inputs["noise"] not in seen
                    and set(slot["models"])==set(ex.PROPOSALS),"Incorrect assignment or input")
            seen.add(inputs["noise"])
            ex.insert(env,slot["fields"],dict(reset_seeds=ids,initial=ids),obs,current,reset,streams)
            for m in ex.PROPOSALS:
                model = slot["models"][m]
                if m=="field":
                    prev = policies[env,ds,"state"]
                    require(model==dict(prev,observer_id=None,dynamics_id=None),"Changed field map")
                else:
                    require(model==policies[env,ds,m],"Mismatched original policy")
            for precision,values in slot["fields"].items():
                for seed,digest in zip(ids.tolist(),values,strict=True):
                    if digest in past[env][precision]:
                        collisions.append((env,i,ds,seed,precision,digest))
    require(book["fresh"]==len(reset)-book["old"]==24576 and len(collisions)==2,
            "Unexpected reset count or overlap")
    for link,expected,match in zip(book["historical_matches"],reg.LINKS,collisions,strict=True):
        i,d,new,part,ds,old,digest = expected
        env = "cg_ks"
        low = int(ex.cg._seeds(env,ds,part,1)[0][0])
        grant = book["roster"][f"{env}_{d}"]
        offset = new-int(ex.cg._seeds(env,grant["bank"],"test",1)[0][0])
        history = banks[env,ds]
        require(match==(env,i,d,new,"f32",digest) and link["f32"]==digest
                and history["initial_ids_f32"][part][old-low]==digest and ds!=d
                and link["f64"]==[history["initial_ids"][part][old-low],grant["fields"]["f64"][offset]]
                and 0<link["max_abs"]<2.e-9 and len(set(link["f64"]))==2
                and [link[k] for k in ("block","ds","reset","earlier_split","earlier_ds","earlier_reset")]
                ==list(expected[:-1]),"Changed KS cross-block linkage")
    return book["roster"]


def closure(root,groups,workers):
    tasks = {c["experiment_id"]:c for rows in groups.values() for c in rows}
    require(set(tasks)=={d.name for d in (root/"jobs").iterdir() if d.is_dir()},"Open native roster")

    def one(key):
        folder = root/"jobs"/key
        row = read(folder/"status.json")
        validate(tasks[key],row,ORIGIN)
        require(row["status"]=="complete" and not row["failure_reason"] and row["exit_code"]==0
                and not (folder/"active").exists() and row["metrics"]["preflight"]==BANK
                and row["metrics"]["replays"]==4,"Unfinished native run")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one,sorted(tasks)))


def first(mask):
    return np.where(mask.any(1),mask.argmax(1)+1,-1).tolist()


def same(x,y,label):
    require(x.shape==y.shape and np.allclose(x,y,atol=1.e-9,rtol=2.e-11,equal_nan=True),label)


def series(v):
    return [float(x) if np.isfinite(x) else None for x in v]


def prefix(data,rule,end):
    """Cumulative charges in native units and per-field project units, without listwise deletion."""
    stop = slice(None,end)
    x = {k:v[:,stop] for k,v in data.items() if k!="sample"}
    valid = x["available"]
    complete = valid.all(1)
    effort = np.square(x["action"].astype(float)).sum(-1)
    field = x["field"]
    amount = effort.sum(1)
    project = (field+(.01/8)*effort).sum(1)
    native = x["native"].sum(1)
    corrected = 256.*(field.sum(1)+x["pre"][:,0]-field[:,-1])+amount
    same(native,corrected,"Endpoint debit does not telescope")
    require(np.array_equal(complete,np.isfinite(project)&np.isfinite(native)),"Wrong prefix validity")
    result = dict(project=series(project),native=series(native),norm2=series(amount),final=series(field[:,-1]),
                  steps=valid.sum(1).tolist(),nonzero=(effort>0).sum(1).tolist())
    if rule in ("project","native"):
        # The last native charge has no within-prefix successor. Its action fee is still due.
        relative = x["free"]-field
        local_p = x["free"]-(field+.01*effort/8)
        local_n = 256*x["free"]-(256*field+effort)
        local_n[:,-1] = -effort[:,-1]
        for name,saving in (("project",local_p),("native",local_n)):
            result[name+"_local"] = series(saving.sum(1))
            result[name+"_min"] = series(saving.min(1))
            result[name+"_bad"] = (saving<0).sum(1).tolist()
        require((relative[valid]>=0).all() and (local_p[valid]>=0).all(),
                "A checked command increased its one-step project charge")
        if rule=="native":
            require((local_n[:,:-1][valid[:,:-1]]>=0).all() and
                    (end<100 or (x["action"][:,-1][valid[:,-1]]==0).all()),
                    "Native check or final zero violated")
        result["disagree_early"] = x["disagree"][:,:-1].sum(1).tolist()
        result["disagree_end"] = x["disagree"][:,-1].astype(int).tolist()
        result["last_norm2"] = series(effort[:,-1])
        result["sum_field_delta"] = series(relative.sum(1))
        result["last_field_delta"] = series(relative[:,-1])
    return result


def independent(trace,rule,has_monitor,ends=ENDS):
    """Recompute choices, clock, failure labels and prefix estimands with NumPy only."""
    require(set(trace)==TRACE and rule in RULES,"Unexpected external trace")
    t = {k:v.numpy() for k,v in trace.items()}
    n,h = t["pre"].shape
    require(h==max(ends) and all(x.shape==((h,256) if k=="sample" else
            (n,h,8) if k in ("action","proposal") else (n,h)) for k,x in t.items()),"Trace dimensions")
    require(all(t[k].dtype==np.bool_ for k in ("available","chose","physical","latent","bad_proposal","bad_free"))
            and t["action"].dtype==t["proposal"].dtype==np.float32
            and all(t[k].dtype==np.float64 for k in ("pre","field","native","paid_native","free_native",
                                                       "free","proposed","sample","monitor")),"Trace precision")
    ok = t["available"]
    active = np.column_stack([np.ones(n,bool),ok[:,:-1]])
    cause = t["module"]
    require(np.isin(cause,[0,1,2,3,6,7]).all() and (cause[~active]==0).all()
            and np.array_equal(ok,active & (cause==0))
            and np.array_equal(cause==7,t["bad_free"]|t["bad_proposal"]),"Missed failure step")
    trial = rule in ("native","project")
    attempted = active & np.isin(cause,[0,7])
    pre,field = t["pre"],t["field"]
    require(np.array_equal(np.isfinite(pre),active) and np.array_equal(pre[:,1:],field[:,:-1],equal_nan=True)
            and np.array_equal(np.isfinite(field),ok) and (field[ok]>=0).all(),"State timing or censoring")
    require(np.array_equal(t["physical"],(cause==7)|(ok & (field>100*np.maximum(1,pre[:,:1])))),
            "Changed field alarm")
    monitor = t["monitor"]
    expected = active & (~np.isfinite(monitor)|(monitor>100)) if has_monitor else np.zeros_like(ok)
    require(np.array_equal(t["latent"],expected) and (has_monitor or np.isnan(monitor).all()),
            "Changed observer alarm")
    action = t["action"].astype(float)
    u = t["proposal"].astype(float)
    norm = np.square(u).sum(-1)
    require((np.abs(u[attempted])<=.600001).all() and np.isnan(action[~ok]).all(),"Action bound or mask")
    if rule=="zero":
        require((u[attempted]==0).all(),"Nonzero reference command")
    a = attempted & ~t["bad_proposal"]
    same(t["paid_native"][a],(256*pre+norm)[a],"Proposed pre-step debit")
    require(np.isfinite(t["proposed"][a]).all(),"Unmarked invalid proposal")
    if trial:
        b = attempted & ~t["bad_free"]
        same(t["free_native"][b],(256*pre)[b],"Free pre-step debit")
        require(np.isfinite(t["free"][b]).all(),"Unmarked invalid untreated trial")
        p0,p1 = t["free"],t["proposed"]+(.01/8)*norm
        n0,n1 = 256*p0,256*t["proposed"]+norm
        post = (p0-p1>1.e-9*np.maximum(1,np.maximum(p0,p1))) & ok
        native = (n0-n1>1.e-9*np.maximum(1,np.maximum(n0,n1))) & ok
        if h==100:
            native[:,-1] = False
        chosen = post if rule=="project" else native
        t["disagree"] = post!=native
    else:
        require(np.isnan(t["free"]).all() and np.isnan(t["free_native"]).all()
                and not t["bad_free"].any(),"Invented branch")
        chosen = ok
    require(np.array_equal(t["chose"],chosen)
            and np.array_equal(action[ok],np.where(chosen[:,:,None],u,0.)[ok]),"Selector or action mismatch")
    for key,paid,free in (("native","paid_native","free_native"),("field","proposed","free")):
        value = np.where(ok,np.where(chosen,t[paid],t[free]),np.nan)
        require(np.array_equal(t[key],value,equal_nan=True),"Branch debit mismatch")
    fee = np.square(action).sum(-1)
    same(t["native"][ok],(256*pre+fee)[ok],"Incorrect native reward timing")
    same(field[0,ok[0]],np.square(t["sample"][ok[0]]).mean(-1),"Replay field")
    alarms = {name:first(t[name]) for name in ("physical","latent","bad_proposal","bad_free")}
    alarms["numerical"] = first(cause!=0)
    alarms["module"] = cause.max(1).tolist()
    report = {str(end):prefix(t,rule,end) for end in ends}
    return dict(alarms=alarms,by_horizon=report,trace_id=ident(hashes(trace)),
                action_id=tensor_id(trace["action"]),initial=series(pre[:,0]))


def collect(args):
    root,c,slot = args
    row,attempt = record(root/"jobs"/c["experiment_id"],c,ORIGIN)
    path = attempt/"traces.pt"
    m = row["metrics"]
    require(sha(path)==m["sha256"],"Corrupt native trace")
    rec = load(path)
    name = c["method"]
    require(rec["task"]==c and rec["inputs"]==slot["inputs"] and rec["models"]==slot["models"][name]
            and m["models"]==rec["models"] and m["inputs"]==ident(rec["inputs"])
            and set(rec["traces"])==set(RULES),"Changed model, input or rule")
    z = rec["traces"]
    initial = z["zero"]["pre"][:,0]
    require(initial.shape==(256,) and all(torch.equal(initial,v["pre"][:,0]) for v in z.values()),
            "Different initial state energies")
    # All three controlled histories see the same measurements and initial memory at decision 1.
    for rule in ("project","native"):
        for key in ("proposal","proposed","paid_native","monitor"):
            require(np.array_equal(z[rule][key][:,0].numpy(),z["raw"][key][:,0].numpy(),equal_nan=True),
                    "First proposal not paired")
    require(np.array_equal(z["project"]["free"][:,0].numpy(),z["native"]["free"][:,0].numpy(),equal_nan=True),
            "First free call not paired")
    complete = z["project"]["available"][:,0]
    require(torch.equal(z["project"]["free"][complete,0],z["zero"]["field"][complete,0]),
            "First free trial disagrees with reference")
    outcomes = {rule:independent(z[rule],rule,rule!="zero" and name!="field") for rule in RULES}
    checkpoint = rec["models"]["observer_id"] or rec["models"]["dynamics_id"] or rec["models"]["anchor_id"]
    row.update(outcomes=outcomes,environment=c["env"],hypothesis=c["hypothesis"],dataset_seed=c["ds"],
               training_seed=c["seed"],test_seed=c["bank"],evaluation_seed=c["evaluation_seed"],
               checkpoint=checkpoint,endpoints_id=ident(outcomes))
    return raw(row)


def verify_entry(row,c,slot):
    validate(c,row,ORIGIN)
    for attempt in row["earlier_attempts"]:
        validate(c,attempt,ORIGIN)
        require(attempt["status"]=="failed" and attempt["failure_reason"],"Invisible retry")
    require(row["status"]=="complete" and row["exit_code"]==0 and not row["failure_reason"],
            "Missing assignment")
    model = slot["models"][c["method"]]
    m = row["metrics"]
    require(row["environment"]==c["env"] and row["dataset_seed"]==c["ds"]
            and row["training_seed"]==c["seed"] and row["test_seed"]==c["bank"]==slot["bank"]
            and row["evaluation_seed"]==c["evaluation_seed"]==slot["obs"] and row["hypothesis"]==c["hypothesis"]
            and row["checkpoint"]==(model["observer_id"] or model["dynamics_id"] or model["anchor_id"])
            and m["models"]==model and m["inputs"]==ident(slot["inputs"]) and m["replays"]==4
            and m["preflight"]==BANK and len(m["sha256"])==64,"Unmatched trial")
    data = row["outcomes"]
    require(set(data)==set(RULES) and ident(data)==row["endpoints_id"],"Changed endpoints")
    for rule,value in data.items():
        require(len(value["trace_id"])==len(value["action_id"])==64 and len(value["initial"])==256
                and value["initial"]==data["zero"]["initial"]
                and set(value["by_horizon"])=={"20","100"}
                and all(len(x)==256 for a in (value["alarms"],*value["by_horizon"].values()) for x in a.values()),
                "Missing endpoint")


def stream(folder,slots=None):
    groups,proof = registry()
    meta = read(folder/"manifest.json")
    if slots is None:
        slots = check_bank(read_gz(folder/"preflight.json.gz"),folder.parent/"cg_blocks")
    require(meta["lock"]==proof and set(meta["shards"])==set(groups) and meta["jobs"]==576
            and meta["preflight_sha256"]==BANK,"Changed manifest")
    for env,tasks in groups.items():
        h = hashlib.sha256()
        ref = {}
        with gzip.open(folder/(env+".jsonl.gz"),"rb") as f:
            for line,c in zip(f,tasks,strict=True):
                h.update(line)
                row = json.loads(line)
                verify_entry(row,c,slots[f"{env}_{c['ds']}"])
                digest = ident(row["outcomes"]["zero"])
                require(ref.setdefault(c["ds"],digest)==digest,"Untreated references disagree")
                yield row
        require(meta["shards"][env]==dict(jobs=len(tasks),sha256=h.hexdigest()),"Changed external shard")


def export(root,out,workers,parent):
    groups,proof = registry()
    closure(root,groups,workers)
    receipt = read(root/"preflight.json")
    slots = check_bank(receipt,parent)
    out.mkdir(parents=True,exist_ok=False)
    write_gz(out/"preflight.json.gz",receipt)
    shards = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for env,tasks in groups.items():
            digest = hashlib.sha256()
            args = [(root,c,slots[f"{env}_{c['ds']}"]) for c in tasks]
            with open_gzip(out/(env+".jsonl.gz")) as f:
                for line in pool.map(collect,args):
                    digest.update(line)
                    f.write(line)
            shards[env] = dict(jobs=len(tasks),sha256=digest.hexdigest())
            print(env,"verified",len(tasks),flush=True)
    doc = dict(lock=proof,jobs=576,shards=shards,preflight_sha256=BANK)
    (out/"manifest.json").write_text(json.dumps(doc,allow_nan=False,indent=2)+"\n",encoding="utf8",newline="\n")
    require(read_gz(out/"preflight.json.gz")==receipt and sum(1 for _ in stream(out,slots))==576,
            "Public data incomplete")
    print("Verified 576 native feedback jobs and 2304 native replay checks",flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ex.STUDY)
    p.add_argument("--parent",type=Path,default=ex.PARENT)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--check",action="store_true")
    p.add_argument("--inputs-only",action="store_true")
    a = p.parse_args()
    if a.inputs_only:
        print("Checked native banks",len(check_bank(read_gz(a.out/"preflight.json.gz"),a.out.parent/"cg_blocks")))
    elif a.check:
        print("Checked jobs",sum(1 for _ in stream(a.out)))
    else:
        export(a.root,a.out,a.workers,a.parent)
