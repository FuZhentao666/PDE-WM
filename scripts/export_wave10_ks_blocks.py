"""Release only a complete preregistered KS study. Validate traces against fresh replays."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_wave10_ks_blocks as plan
from scripts.export_wave10_kernel import status
from scripts.export_wave10_phase import require, read, open_gzip, raw
from pde_wm.wave10 import common as cm, bank, telemetry, planning
from pde_wm.wave10.common import ident, hashes, load, tensor_id, sha, environment
from pde_wm.wave10.public_arrays import pack, unpack
from pde_wm.wave10.experiment import observation
from pde_wm.wave10.filters import FrozenFilter, ClassicalFilter
from pde_wm.wave10.observer import Causal
from pde_wm.wave10_kernel import same, plan_cost
from pde_wm import wave10_ks_blocks as ex

DEST = ROOT/"results/wave10_archive/ks_blocks"
CHECKS = (0, 49, 99, 249, 499)


@lru_cache(maxsize=1)
def schedule():
    groups = {d:[] for d,_ in plan.BLOCKS}
    for state in plan.PHASES:
        for c in plan.tasks(state):
            groups[c["ds"]].append(c)
    return groups


def linear_gradient(fit, initial, h=6):
    """Adjoint gradient of a mean quadratic cost evaluated at the zero plan."""
    a,b,f = [fit[k].double() for k in ("a_lin","b_lin","f_lin")]
    z = initial.double()
    predicted = []
    for _ in range(h):
        z = z @ a.T + f
        predicted.append(z)
    lam = torch.zeros_like(z)
    rows = []
    for state in reversed(predicted):
        lam = (2./h)*state + lam @ a
        rows.append(lam @ b)
    return torch.stack(rows[::-1], 1).flatten(1)


def physical_gradient(x, basis):
    """Derivative of the actual six-period mean cost at the common initial field."""
    pde = environment(x["meta"]).double()
    a = torch.zeros(len(x["initial"]),6,8, dtype=torch.double, requires_grad=True)
    delta = torch.zeros(len(a), basis.shape[1], dtype=torch.double)
    cost = plan_cost(pde, x["initial"].double(), basis.double(), delta, a, x["param"])
    return torch.autograd.grad(cost.sum(), a)[0].flatten(1)


def directional(estimate, q, source):
    """Apply both Jacobians to the actual initial estimation errors in common POD units."""
    physical = source["physical"]
    linear = source[str(q)]
    error = estimate.double() - source["truth"]
    inside = error @ source["projection"]
    outside = error-inside
    values = {}
    for name,z in (("full",error),("inside",inside),("outside",outside)):
        actual = torch.bmm(physical,z.unsqueeze(-1)).squeeze(-1)
        approx = z @ linear.T
        for k,x in (("state",z),("physical",actual),("linear",approx),("gap",actual-approx)):
            values[name+"_"+k] = telemetry.list_finite(x.square().sum(-1))
        values[name+"_dot"] = telemetry.list_finite((actual*approx).sum(-1))
    return values


def derivative(r, directory, x, source=None):
    from scripts.summarize_wave10_kernel import metrics
    from pde_wm.wave10.filters import projections
    from pde_wm.wave10.physical import maps
    from pde_wm.wave10_kernel import difference
    d = r["configuration"]["ds"]
    result = load(directory/"response.pt")
    m = r["metrics"]
    require(ident(hashes(result)) == m["response"] and m["pair_id"] == x["pair_id"] and
            m["inputs"] == x["input_id"], "Changed mixed derivative inputs or outputs")
    basis = load(ex.fit_path(d,-4))["anchor"]["pod_basis"]
    w = (basis.T @ maps(environment(x["meta"]))[0]).double()
    same(w, result["w"])
    p = w @ torch.linalg.pinv(w)
    require(int(torch.linalg.matrix_rank(p)) == 8, "Readout has changed rank")
    g = physical_gradient(x, basis)
    response, check = result["physical"], result["checks"]
    require(tuple(response.shape) == (256,48,32) and torch.isfinite(response).all(), "Mixed derivative")
    same(check, difference(environment(x["meta"]).double(), x["initial"].double(), basis.double(),
                           6, x["param"], response))
    torch.testing.assert_close(check[:,0], check[:,1], atol=2.e-6, rtol=1.e-4)
    diagnostics = {}
    if source is not None:
        source.update(physical=response,projection=p,
                      truth=x["initial"].flatten(1).double() @ basis.double()/len(basis))
    for q in (-4,-3,1):
        fit = load(ex.fit_path(d,q))["anchor"]
        require(ident(hashes(fit)) == m["fits"][str(q)], "Response uses a different fit")
        mat = projections({k:fit[k].double() for k in ("a_lin","b_lin")})/3.
        same(mat, result[str(q)])
        if source is not None:
            source[str(q)] = mat
        stats = metrics(response.numpy(),mat.numpy(),p.numpy())
        diagnostics[str(q)] = {k:np.asarray(v).tolist() for k,v in stats.items()}
    r["mixed"] = dict(checks=check.tolist(), physical_gradient=g.tolist(), sensitivity=diagnostics,
                      sha256=sha(directory/"response.pt"))


def replay_eval(r, folder, x, source=None):
    c,m = r["configuration"],r["metrics"]
    v = tuple(c["arm"])
    method,objective,treatment,q,zfit = v
    d,t = c["ds"], c["label"]
    n,h = x["n"], x["horizon"]
    path = folder/"trace.pt"
    record = load(path)
    tr = record["trace"]
    require(ident(hashes(tr)) == m["trace_id"] and tensor_id(tr["action"]) == m["action_id"] and
            all(m[k] == x[k] == record[k] for k in ("pair_id","input_id")), "Unpaired evaluation")
    require(all(m[k] == y for k,y in telemetry.summarize(tr,x).items()), "Changed telemetry")
    require(m["first_rel_l2"] == telemetry.list_finite(tr["rel_l2"][:,0]) and
            m["path_rel_l2"] == telemetry.list_finite(tr["rel_l2"].double().mean(1)), "Changed field error")
    options, proof = ex.select(d,t,v,x)
    model = options.get("model")
    ordinary = FrozenFilter(model) if model is not None else ClassicalFilter(options["dmdc"])
    learned = objective in ex.OBJECTIVES
    if learned:
        net = options["observer"].observer
        ctrl = Causal(net)
        w = net.direction
        inverse = torch.linalg.pinv(w.double()).float()
    pde = environment(x["meta"])
    u = x["initial"]
    previous, total = u.new_zeros(n,8),u.new_zeros(n)
    threshold = 100.*bank.energy(u).clamp_min(1.)
    residual = 0.
    proof["first_y"] = tensor_id(tr["y"][:,0])
    probes = [k for k in CHECKS if k < h]
    with torch.no_grad():
        for k in range(h):
            y,mask = observation(pde,u,x,k)
            same(y,tr["y"][:,k])
            a = tr["action"][:,k].contiguous()
            if model is None:
                expect,aux = ordinary.update(k,y,mask,previous)
                same(a,expect)
                post = aux["posterior"]
                expected_field = (post[:,:options["dmdc"]["d0"]] @ options["dmdc"]["D_pod"].T).float().view_as(u)
            else:
                if not learned or treatment in ("shadow","carry"):
                    b,aux = ordinary.update(k,y,mask,previous)
                    post = b
                if learned:
                    raw_z,readout = ctrl.update(k,y,mask,previous)
                    if k == 0:
                        proof.update(first_raw=tensor_id(raw_z), first_readout=tensor_id(readout))
                    values = [raw_z,ctrl.memory[0],readout]
                    if treatment == "shadow":
                        values.append(b)
                    vals = torch.cat(values,1)
                    same((~torch.isfinite(vals) | (vals.abs()>100.)).any(1),tr["observer_flag"][:,k])
                    if treatment == "whole":
                        post = raw_z
                    elif treatment in ("shadow","carry","oracle"):
                        base = model.encode_privileged(u) if treatment == "oracle" else b
                        post = base + (readout-base @ w) @ inverse
                        if treatment == "carry":
                            ordinary.z = post
                    elif treatment == "reflect":
                        post = 2.*(readout @ inverse) - raw_z
                    elif treatment == "zero":
                        post = readout @ inverse
                    else:
                        raise ValueError("Unregistered intervention")
                    err = (post.double() @ w.double()-readout.double()).norm(dim=1)
                    err /= 1.+post.double().norm(dim=1)*torch.linalg.matrix_norm(w.double(), ord=2)
                    residual = max(residual,float(err.nan_to_num(nan=0.).max()))
                saved = tr["plan"][:,k].contiguous()
                same(saved[:,0],a)
                if k in probes:
                    warm = None if not k else planning.shifted(tr["plan"][:,k-1].contiguous())
                    with torch.enable_grad():
                        plan0 = planning.optimize(model,post,previous,warm=warm,steps=6,length=6)[0]
                    same(plan0,saved)
                expected_field = model.decode(post)
            same(post.float(),tr["posterior"][:,k])
            same((~torch.isfinite(post) | (post.abs()>100.)).any(1),tr["filter_flag"][:,k])
            from pde_wm.wave10.experiment import _l2
            same(_l2(expected_field,u),tr["rel_l2"][:,k])
            u = bank.step(pde,u,a,None,x["param"])
            field,fee = bank.energy(u),bank.effort(a)
            same(field,tr["field"][:,k])
            same(fee,tr["effort"][:,k])
            same(field+fee,tr["cost"][:,k])
            total += field+fee
            same(total,tr["cumulative"][:,k])
            phys = ~bank.finite(u) | ~torch.isfinite(total) | (field>threshold)
            same(phys,tr["physical_flag"][:,k])
            previous = a
    require(proof == m["proof"] and residual <= 5.e-6, "Changed sources or actuator coordinates")
    flags = tr["filter_flag"]
    if learned:
        flags = flags | tr["observer_flag"]
    same(flags,tr["latent_flag"])
    require(m["first_filter"] == telemetry.signed_first(tr["filter_flag"]).tolist() and
            m["first_observer"] == (telemetry.signed_first(tr["observer_flag"]).tolist() if learned else None),
            "Misreported alarm")
    r["validation"] = dict(steps=n*h, plans=len(probes)*n if model is not None else 0,
                           readout_residual=residual, first_post=tensor_id(tr["posterior"][:,0]),
                           trace_sha256=sha(path))
    if method == "linear" and source is not None:
        r["directional"] = directional(tr["posterior"][:,0],q,source)
    if method == "linear" and treatment == "whole":
        fit = load(ex.fit_path(d,q))["anchor"]
        g = linear_gradient(fit,tr["posterior"][:,0])
        r["gradient"] = [telemetry.list_finite(v) for v in g]


def inputs(r, folder, x, source=None):
    c,m = r["configuration"],r["metrics"]
    d,t,stage = c["ds"],c["label"],c["phase"]
    if stage == "draw":
        require(m == ex.holdout.inspect_bank("ks",d,ex.N,cm.dataset("ks",d)), "Generated data changed")
    elif stage == "prepare":
        original = load(ex.fit_path(d,-4))
        require(original["info"]["dataset_sha256"] == sha(cm.dataset("ks",d)) and
                m["original"]["anchor_id"] == original["id"] and
                m["dmdc"] == ident(hashes(original["dmdc"])), "Input identity")
        for q in (-4,-3,1):
            obj = load(ex.fit_path(d,q))
            ex.ridge.common(original["anchor"],obj["anchor"])
            require(obj["id"] == m["fits"][str(q)]["anchor_id"] == ident(hashes(obj["anchor"])),
                    "Damaged identification")
            require(all(original["info"][k] == obj["info"][k] for k in ("train","validation")),
                    "Changed identification data")
        require(m["inputs"]["input_id"] == x["input_id"] and m["inputs"]["zero_id"] == x["zero_id"],
                "Changed measurement bank")
        r["checkpoint"] = str(ex.fit_path(d,-4))
    elif stage == "train":
        _,summary,p = ex.model_at(d,t,c["method"],c["power"])
        require(summary == m, "Changed dynamics fit")
        history = read(p.parent/"history.json")
        r["training_curve"] = history.pop("history")
        require(history == m, "Wrong model history")
        r["checkpoint"] = str(p)
    elif stage == "teach":
        from pde_wm.wave10.teaching import file_for
        path = file_for("ks",d,c["shard"])
        obj = load(path)
        require(all(m[k] == val for k,val in obj["meta"].items()) and
                m["stream_id"] == ident(hashes(obj["fields"])), "Teacher stream changed")
        r["checkpoint"] = str(path)
    elif stage in ("observer","fir"):
        from pde_wm.wave10 import fir,observer
        fn = (fir if stage == "fir" else observer).restore_observer
        net,summary = fn("ks",d,t,c["objective"],"extended")
        require(summary == m and m["state_id"] == ident(hashes(net.state_dict())), "Corrupt observer")
        r["checkpoint"] = m["path"]
    elif stage == "derivative":
        derivative(r,folder,x,source)
        r["checkpoint"] = str(ex.fit_path(d,-4))
    elif stage == "feedback":
        previous = load(folder/"panel.pt")
        with tempfile.TemporaryDirectory() as path:
            new = ex.panel.run(Path(path),env="ks",ds=d,schedule="stationary",seed=t,n=ex.N,horizon=ex.H,
                               cohort="confirm",device="cpu",match_cpu=True,arms=ex.FEEDBACK)
            replay = load(Path(path)/"panel.pt")
            require(new == m and previous["labels"] == replay["labels"] and
                    previous["pair_id"] == replay["pair_id"] == x["pair_id"] and
                    hashes(previous["trace"]) == hashes(replay["trace"]), "Feedback replay failed")
        r["validation"] = dict(steps=ex.H*ex.N*len(previous["labels"]), plans=0, trace_sha256=sha(folder/"panel.pt"))
        r["checkpoint"] = [s["path"] for s in m["observer"].values()]
    elif stage == "eval":
        replay_eval(r,folder,x,source)
        r["checkpoint"] = m["proof"].get("checkpoint",str(ex.fit_path(d,-4)))
    else:
        raise ValueError(stage)


def check(r, c, pub):
    require(c == r["configuration"] and r["experiment_id"] == c["experiment_id"], "Unexpected KS run")
    require(all(r[k] == pub[k] for k in ("git_commit","source_sha256")) and
            c["preregistration"] == pub["protocol_sha256"], "Unregistered revision")
    require(r["status"] == "complete" and r["exit_code"] == 0 and not r["failure_reason"] and
            r["runtime"]>0 and r["device"] == c["device"] and
            (r["card"] is not None) == (c["device"] == "cuda"), "Unfinished KS run or device mismatch")
    for v in r["earlier_attempts"]:
        require(v["configuration"] == c and v["status"] == "failed" and v["failure_reason"]
                and all(v[k] == pub[k] for k in ("git_commit","source_sha256")), "Unknown earlier attempt")
    if c["phase"] in ("eval","feedback"):
        size = c["n"] * c["horizon"] * (5 if c["phase"]=="feedback" else 1)
        num = c["n"] * len(CHECKS) if c["phase"]=="eval" and c["arm"][0] != "dmdc" else 0
        require(size == r["validation"]["steps"] and num == r["validation"]["plans"],
                "Incomplete replay or plan checks")
    if c["phase"] == "eval":
        require(("directional" in r)==(c["arm"][0]=="linear") and
                r["validation"]["readout_residual"] <= 5.e-6 and
                ("gradient" in r) == (c["arm"][0] == "linear" and c["arm"][2] == "whole"),
                "Readout or gradient evidence missing")


def get(c, pub, x, source=None):
    root = ex.STUDY/"jobs"/c["experiment_id"]
    r,folder = status(root,c,original=True)
    r["earlier_attempts"] = [read(v/"run.json") for v in sorted(root.glob("attempt_*")) if v != folder]
    stage = c["phase"]
    seed = c.get("seed")
    if stage == "teach":
        seed = r["metrics"]["training_seed"]
    if stage == "eval":
        seed = 42 if c["arm"][0] in ("linear","dmdc") and c["arm"][1] == "kf" else c["label"]
    if stage == "feedback":
        seed = c["label"]
    r.update(hypothesis=c["hypothesis"], dataset_seed=c["ds"], training_seed=seed, environment="ks",
             evaluation_seed=x["eval_seed"] if stage in ("prepare","feedback","derivative","eval") else None,
             checkpoint=None)
    inputs(r,folder,x,source)
    check(r,c,pub)
    return encode_record(r)


def encode_record(r):
    """Only feedback and evaluation jobs have trajectories. Fit rows count samples."""
    return raw(pack(r) if r["configuration"]["phase"] in ("eval", "feedback") else r)


def block(spec):
    folder,d = spec
    torch.set_num_threads(1)
    pub = read(plan.LOCK)
    x = ex.bank(d)
    digest = hashlib.sha256()
    count = 0
    source = {}
    dest = folder/f"d{d}.jsonl.gz"
    with open_gzip(dest) as out:
        for c in schedule()[d]:
            line = get(c,pub,x,source)
            out.write(line)
            digest.update(line)
            count += 1
    info = dict(jobs=count, sha256=digest.hexdigest())
    print("Validated",d,count,flush=True)
    return f"d{d}",info


def verify_certificate(record, pub):
    payload = {k:v for k,v in record.items() if k!="sha256"}
    require(ident(payload)==record["sha256"] and payload["publication"]==pub, "Bad eligibility record")
    load_keys = lambda group:{int(k):v for k,v in payload[group].items()}
    counts = plan.validate(load_keys("earlier"),load_keys("new"))
    require(counts == payload["distinct"], "Bad eligibility counts")


def records(folder):
    doc = read(folder/"manifest.json")
    pub = read(plan.LOCK)
    require(doc["publication"] == pub and doc["jobs"] == pub["jobs"] == 3296 and
            set(doc["shards"]) == {f"d{d}" for d,_ in plan.BLOCKS}, "Missing independent KS blocks")
    with gzip.open(folder/"eligibility.json.gz","rb") as f:
        data = f.read()
    require(hashlib.sha256(data).hexdigest() == doc["eligibility"], "Eligibility digest")
    cert = json.loads(data)
    verify_certificate(cert,pub)
    for d,ts in schedule().items():
        digest = hashlib.sha256()
        verified = []
        with gzip.open(folder/f"d{d}.jsonl.gz","rb") as f:
            for line,c in zip(f,ts,strict=True):
                digest.update(line)
                v = unpack(json.loads(line))
                check(v,c,pub)
                if c["phase"]=="draw":
                    require(v["metrics"]==cert["new"][str(d)], "Wrong draw")
                verified.append(v)
        require(doc["shards"][f"d{d}"] == dict(jobs=len(ts),sha256=digest.hexdigest()), "Changed KS record")
        yield d,verified


def export(folder,workers):
    pub = read(plan.LOCK)
    cert = read(ex.STUDY/"preflight.json")
    verify_certificate(cert,pub)
    for batch in schedule().values():
        for c in batch:
            path = ex.STUDY/"jobs"/c["experiment_id"]
            require((path/"status.json").is_file() and not (path/"active").exists() and
                    read(path/"status.json")["status"] == "complete", "Withhold until all jobs are complete")
    folder.mkdir(parents=True,exist_ok=False)
    data = raw(cert)
    with open_gzip(folder/"eligibility.json.gz") as f:
        f.write(data)
    with ProcessPoolExecutor(workers) as pool:
        shards = dict(pool.map(block, [(folder,d) for d,_ in plan.BLOCKS]))
    result = dict(jobs=sum(row["jobs"] for row in shards.values()), publication=pub, shards=shards,
                  eligibility=hashlib.sha256(data).hexdigest())
    (folder/"manifest.json").write_bytes(raw(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=10)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--verify",action="store_true")
    options = p.parse_args()
    if not options.verify:
        export(options.out, options.workers)
    print("Verified", sum(len(batch) for _,batch in records(options.out)))
