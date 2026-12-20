"""Prospective ControlGym pulse audit on fixed fits and new native resets."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import wave10_cg_blocks as prior
from .wave10 import external as cg, external_candidate as fit
from .wave10.common import atomic, hashes, ident, sha
from .wave10.recipes import job
from .wave10.telemetry import event_codes


require = prior.require
ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT/"docs/WAVE10_CG_VETO_PROTOCOL.md"
OLDER = ROOT/"results/wave10_archive/planning/cg_blocks_lock.json"
STUDY = Path("outputs/wave10_cg_veto")
PARENT = Path("outputs/wave10_cg_blocks/publicFinal")
VERSION = "native_pulse_v1"
PROPOSALS = ("contrast", "state", "direct", "fir", "adaptive_linear", "field")
RULES = ("raw", "project", "native")
TASKS = tuple(cg.ENV_IDS)
N, H = 256, 100
TOL = 1.e-9
CHECK = STUDY/"preflight.json"


def design():
    return dict(version=VERSION, document=prior.previous.lf_digest(DOC),
                parent=prior.previous.lf_digest(OLDER), proposals=list(PROPOSALS),
                rules=list(RULES), tasks=list(TASKS), tolerance=TOL, n=N, horizon=H,
                assignments=[[d,s,425309+101*i] for i,(d,s) in enumerate(prior.BLOCKS)])


def recipes():
    book = design()
    digest = ident(book)
    for i,(ds,label,bank) in enumerate(book["assignments"]):
        for proposer in PROPOSALS:
            for env in TASKS:
                _,_,obs = cg._seeds(env,bank,"test",N)
                yield job("cg_veto","Check same-state savings with native and post-step timing.",
                          env=env, ds=ds, method=proposer, seed=label if proposer in fit.OBJECTIVES else 42,
                          block=i, device="cpu", bank=bank, evaluation_seed=obs,
                          preregistration=book["document"], plan_id=digest, n=N, horizon=H)


def earlier():
    return {(t["env"],t["ds"],t["arm"][5:]):t for t in prior.recipes("eval")
            if t["arm"].startswith("half.")}


def records(folder=PARENT):
    """Read only parent identities. Do not reuse parent scores or candidate actions."""
    m = json.loads((folder/"manifest.json").read_bytes())
    require(m["lock"] == json.loads(OLDER.read_bytes()) and m["jobs"] == 2112,
            "Mismatched ControlGym parent")
    old = folder/"preflight.json.gz"
    with gzip.open(old,"rt") as f:
        payload = json.load(f)
    require(ident(payload)==m["preflight_sha256"] and payload["lock"] == m["lock"], "Different parent preflight")
    tasks = earlier()
    banks, ids = {}, {}
    for env in TASKS:
        name = env+".jsonl.gz"
        digest = hashlib.sha256()
        with gzip.open(folder/name,"rb") as f:
            for line in f:
                digest.update(line)
                row = json.loads(line)
                t, data = row["configuration"],row["data"]
                require(row["status"]=="complete" and t["env"]==env, "Incomplete earlier run")
                key = (env,t["ds"])
                if t["stage"] == "prepare":
                    require(key not in banks,"Repeated bank")
                    banks[key] = data["protocol_info"]
                elif t["stage"] == "eval" and t["arm"].startswith("half."):
                    tag = (*key,t["arm"][5:])
                    require(tag not in ids and tasks[tag]==t==data["task"],"Wrong earlier proposal")
                    ids[tag] = {p:data[p] for p in ("anchor_id","observer_id","dynamics_id","map_id")}
        require(digest.hexdigest()==m["shards"][env]["sha256"],"Changed earlier ledger")
    require(set(ids)==set(tasks) and len(ids)==480 and len(banks)==96, "Parent selection")
    require(prior.eligible(payload["history"],{f"{e}_{d}":v for (e,d),v in banks.items()})
            ==payload["check"], "Earlier disjointness evidence")
    return payload["history"],banks,ids


def history(old,banks):
    used = {e:{p:set(old[e][p]) for p in ("f64","f32")} for e in TASKS}
    seeds, streams = set(),set()
    for env in TASKS:
        for ds,n in (*prior.PRIOR,*[(d,N) for d,_ in prior.BLOCKS]):
            for tag,length in (("train",cg.TRAIN_SIZE),("val",cg.VAL_SIZE),("test",n)):
                ids,a,z = cg._seeds(env,ds,tag,length)
                seeds.update(ids.tolist())
                streams.update((a,z))
        for d,_ in prior.BLOCKS:
            rec = banks[env,d]
            for p,k in (("f64","initial_ids"),("f32","initial_ids_f32")):
                for values in rec[k].values():
                    used[env][p].update(values)
    return used, seeds, streams


def generate(env,bank,n=N,h=H):
    seeds,_,obs = cg._seeds(env,bank,"test",n)
    episodes,x = cg._initial(env,seeds)
    M = torch.from_numpy(episodes[0].C.copy())
    noise = cg.NOISE_STD*torch.randn(n,h+1,10,generator=torch.Generator().manual_seed(obs))
    require(all(r.n_steps>=h and np.array_equal(M.numpy(),r.C) for r in episodes),"Unexpected sensors")
    return dict(reset_seeds=seeds,initial=x,C=M,noise=noise),obs


def insert(env,fields,batch,obs,used,seeds,streams):
    ids = batch["reset_seeds"].tolist()
    require(len(set(ids))==len(ids)==len(batch["initial"]) and max(ids)<2**32
            and not seeds.intersection(ids),"Reused native reset ID")
    require(obs not in streams and obs<2**32,"Repeated sensor stream")
    for precision in ("f32","f64"):
        values = fields[precision]
        require(len(values)==len(set(values))==len(ids) and not used[env][precision].intersection(values),
                f"Native initial field repeated in {env} at {precision}")
    for precision,values in fields.items():
        used[env][precision].update(values)
    seeds.update(ids)
    streams.add(obs)


def load_proposer(pack,w,h,t,proposer):
    if proposer=="field":
        return None
    return (prior.RidgePolicy(t,pack,w) if proposer=="fir" else
            fit.Policy(t,pack,pack["info"]["meta"],w,h))


def fitted(policy,pack,w,h):
    return dict(anchor_id=pack["id"], map_id=ident(hashes(dict(W=w,H=h))),
                observer_id=None if policy is None else policy.observer_id,
                dynamics_id=None if policy is None else policy.dynamics_id)


def preflight():
    old,banks,expected = records()
    used,seeds,streams = history(old,banks)
    historical = len(seeds)
    tasks = earlier()
    roster = {}
    noise = {row[k]["noise"] for row in banks.values() for k in ("train","validation","test")}
    for i,(ds,_,bank) in enumerate(design()["assignments"]):
        for env in TASKS:
            pack = prior.checked_pack(env,ds)
            require(ident(pack["info"])==ident(banks[env,ds]),"Local parent does not match the archive")
            w,h = fit.maps(pack["anchor"]["b_lin"])
            models = {}
            for m in PROPOSALS:
                key = (env,ds,m)
                model = load_proposer(pack,w,h,tasks.get(key),m)
                models[m] = fitted(model,pack,w,h)
                if m!="field":
                    require(models[m]==expected[key],"Changed controller weights")
            a,obs = generate(env,bank)
            fields = prior.starts(a["initial"])
            insert(env,fields,a,obs,used,seeds,streams)
            digests = hashes(a)
            require(digests["noise"] not in noise,"Repeated measurement field")
            noise.add(digests["noise"])
            roster[f"{env}_{ds}"] = dict(inputs=digests, obs=obs, models=models, bank=bank, fields=fields)
        print("Checked external block",i+1,flush=True)
    return dict(plan=ident(design()), parent=sha(PARENT/"manifest.json"),
                old=historical,fresh=len(seeds)-historical, roster=roster)


def choices(free, paid, norm2, last):
    """Use double precision energies in per-coordinate units and total squared effort."""
    a,b = free,paid + .01*norm2/8
    accept = (a-b) > TOL*torch.maximum(a,b).clamp_min(1.)
    x,y = free*256,paid*256+norm2
    native = (x-y) > TOL*torch.maximum(x,y).clamp_min(1.)
    if last:
        native = torch.zeros_like(native)
    return accept,native


def advance(states,x,proposal,alive,k):
    z,native,done,trunc,bad = cg._advance(states,x,proposal,alive,k+1)
    require(not done.any() or k+1==H, "Unexpected end of episode")
    return z,native,bad|trunc


def replay_first(env,seed,record):
    """No state replacement and no counterfactual commands in this native trajectory."""
    raw,x = cg._initial(env,[int(seed)])
    for k,u in enumerate(record["action"][0]):
        if not record["available"][0,k]:
            break
        x,fee,bad = advance(raw,x,u[None],torch.ones(1,dtype=torch.bool),k)
        require(not bad.any() and torch.equal(x[0],record["sample"][k])
                and float(fee[0])==float(record["native"][0,k]),"Chosen branch replay mismatch")


@torch.no_grad()
def rollout(env,a,pack,w,policy,rule):
    require(rule in (*RULES,"zero"),"Unregistered execution rule")
    trial = rule in ("project","native")
    seeds = a["reset_seeds"]
    sim,x = cg._initial(env,seeds)
    require(torch.equal(x,a["initial"]) and torch.equal(torch.from_numpy(sim[0].C),a["C"]),
            "Different assignment")
    if trial:
        other,base = cg._initial(env,seeds)
        require(torch.equal(x,base),"Different trial resets")
    n,h = len(x),a["noise"].shape[1]-1
    M,mask = a["C"].float(),torch.ones(n,10)
    prev,alive = torch.zeros(n,8),torch.ones(n,dtype=torch.bool)
    bound = 100.*x.square().mean(-1).clamp_min(1.)
    rows,samples = [],[]
    for k in range(h):
        code = torch.zeros(n,dtype=torch.long)
        latent = torch.zeros(n,dtype=torch.bool)
        monitor = x.new_full((n,),torch.nan)
        if rule=="zero":
            u = torch.zeros_like(prev)
        elif policy is None:
            basis = pack["anchor"]["pod_basis"]
            p = (x.float() @ basis / len(basis)) @ w
            u = fit.half_action(p)
            code[~torch.isfinite(p).all(-1) | ~torch.isfinite(u).all(-1)] = 6
        else:
            y = x.float() @ M.T + a["noise"][:,k]
            u,post,_,aux,plan = policy.step(k,y,mask,prev)
            require(plan is None,"The half-gain arm must be unchanged")
            code = event_codes(y,aux,None,u,x,x.new_zeros(n))
            monitor = post.double().abs().amax(-1)
            latent = alive & (~torch.isfinite(monitor) | (monitor>100.))
        code[~alive] = 0
        attempt = alive & (code==0)
        norm2 = u.double().square().sum(-1)
        require((u[attempt].abs()<=.600001).all(),"Half-gain command outside its box")
        plus,fee,bad = advance(sim,x,u,attempt,k)
        proposed = plus.square().mean(-1)
        bad |= attempt & ~torch.isfinite(proposed*256+norm2)
        free = torch.full_like(proposed,torch.nan)
        free_fee = free.clone()
        other_bad = torch.zeros_like(bad)
        choose = attempt.clone()
        if trial:
            minus,free_fee,other_bad = advance(other,x,torch.zeros_like(u),attempt,k)
            free = minus.square().mean(-1)
            other_bad |= attempt & ~torch.isfinite(free*256)
            post_check,native_check = choices(free,proposed,norm2,k+1==H)
            choose = post_check if rule=="project" else native_check
            x1 = torch.where(choose[:,None],plus,minus)
            native = torch.where(choose,fee,free_fee)
        else:
            x1,native = plus,fee
        code[bad|other_bad] = 7
        available = attempt & (code==0)
        choose &= available
        action = torch.where(choose[:,None],u,torch.zeros_like(u))
        energy = x1.square().mean(-1)
        physical = bad | other_bad | (available & (energy>bound))
        rows.append(dict(pre=x.square().mean(-1).masked_fill(~alive,torch.nan),
                         proposal=u.masked_fill(~alive[:,None],torch.nan),
                         action=action.masked_fill(~available[:,None],torch.nan),
                         proposed=proposed,free=free,paid_native=fee,free_native=free_fee,
                         native=native.masked_fill(~available,torch.nan),
                         field=energy.masked_fill(~available,torch.nan),
                         monitor=monitor.masked_fill(~alive,torch.nan),
                         chose=choose, bad_proposal=bad,bad_free=other_bad,
                         available=available, physical=physical,latent=latent,module=code))
        samples.append(x1[0].clone())
        alive = available
        if trial:
            # Both native instances have consumed one equal-duration period.
            # Sensor draws are discarded and process covariance is zero.
            for i in alive.nonzero().flatten().tolist():
                loser = other[i] if choose[i] else sim[i]
                loser.state = x1[i].numpy().copy()
        if policy is not None:
            policy.mask_failed(alive)
        prev = action.masked_fill(~alive[:,None],0.)
        x = x1.masked_fill(~alive[:,None],0.)
        if (k+1)%10==0:
            print(env,rule,k+1,flush=True)
    result = {key:torch.stack([r[key] for r in rows],1) for key in rows[0]}
    result["sample"] = torch.stack(samples)
    replay_first(env,seeds[0],result)
    return result


def execute(task,authorization):
    env,ds,m = (task[k] for k in ("env","ds","method"))
    pack = prior.checked_pack(env,ds)
    w,h = fit.maps(pack["anchor"]["b_lin"])
    t = earlier().get((env,ds,m))
    require((t is None)==(m=="field"),"No corresponding original policy")
    a,obs = generate(env,task["bank"],task["n"],task["horizon"])
    inputs = hashes(a)
    if authorization is not None:
        require(inputs==authorization["inputs"] and authorization["bank"]==task["bank"]
                and obs==task["evaluation_seed"]==authorization["obs"]
                and prior.starts(a["initial"])==authorization["fields"],"Changed input stream")
    traces = {}
    for rule in RULES:
        policy = load_proposer(pack,w,h,t,m)
        ids = fitted(policy,pack,w,h)
        if authorization is not None:
            require(ids==authorization["models"][m],"Changed policy or map")
        traces[rule] = rollout(env,a,pack,w,policy,rule)
        del policy
    traces["zero"] = rollout(env,a,pack,w,None,"zero")
    return dict(task=task,models=ids,inputs=inputs,traces=traces)


def smoke():
    for cfg in list(recipes())[:3]:
        # Off-roster engineering seeds. No scores are compared or exported.
        trial = dict(cfg,bank=425111,n=2,horizon=4)
        test = execute(trial,None)
        require(all(x["available"].shape==(2,4) for x in test["traces"].values()),"Bad smoke dimensions")
        print(cfg["env"],"engineering check complete",flush=True)


def run(out,cfg,receipt):
    require(cfg in list(recipes()),"Unregistered bank or proposal")
    key = f"{cfg['env']}_{cfg['ds']}"
    record = execute(cfg,receipt["roster"][key])
    path = out/"traces.pt"
    atomic(path,record)
    return dict(inputs=ident(record["inputs"]),models=record["models"],preflight=ident(receipt),
                sha256=sha(path),replays=4)
