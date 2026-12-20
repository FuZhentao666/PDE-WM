"""Join the protected core, historical runs and fifteen auxiliary result ledgers.

Every simulation appears exactly once. Additional after-run diagnostics and
theory tests are validation products, never extra observations.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import replay_wave10_supplements as aux
from scripts.replay_wave10_simulations import BASE,canonical

COMPONENTS={"phase":236,"return":392,"poles":16,"failure":152,"substeps":180,"flux":172,"cg_blocks":2112,
            "crossflow":136,"kernel":194,"ridge":198,"ks_blocks":3296,"ks_analytic":34,"signed_replay":64,"persistence":96,"resolution":192}
KEYS={"experiment_id","hypothesis","git_commit","configuration","dataset_seed","training_seed",
      "evaluation_seed","environment","device","checkpoint","status","runtime","metrics",
      "failure_reason","artifact_path","node","pid"}
STUDIES={"alignment":"phase","decoder":"phase","parity":"phase","moments":"phase","phase":"phase",
         "pilot":"return","return":"return","step":"failure","adaptive":"substeps","precision":"substeps",
         "poles":"poles","flux":"flux","cg_blocks":"cg_blocks","crossflow":"crossflow","kernel":"kernel","ridge":"ridge","ks_blocks":"ks_blocks",
         "ks_analytic":"ks_analytic","signed_replay":"signed_replay","persistence":"persistence","resolution":"resolution"}


def require(cond,reason):
    if not cond:
        raise ValueError(reason)


def unique(items):
    r=dict(items)
    require(len(r)==len(items),"Duplicate field")
    return r


def load(path):
    return json.loads(path.read_bytes(),object_pairs_hook=unique)


def specifications(a,k,doc):
    if k=="failure":
        return {"steps.jsonl.gz":(doc["jobs"],doc["uncompressed_sha256"])}
    if k in ("poles","substeps","crossflow","kernel","ridge","ks_analytic","signed_replay"):
        return {"records.jsonl.gz":(doc["jobs"],doc["sha256"])}
    if k in ("flux","cg_blocks","ks_blocks","persistence","resolution","veto","shear","margin","charge","cg_veto"):
        return {tag+".jsonl.gz":(v["jobs"],v["sha256"]) for tag,v in doc["shards"].items()}
    return {name:(v["records" if k=="phase" else "rows"],v["uncompressed_sha256"])
            for name,v in doc["files"].items()}


def entries(folder,name,check):
    require(re.fullmatch(r"(?:[\w.-]+/)*[\w.-]+\.jsonl\.gz",name) and ".." not in name.split("/"),"Illegal path")
    file=folder/name
    require(file.resolve().is_relative_to(folder.resolve()),"Path outside archive")
    n,h=0,hashlib.sha256()
    with gzip.open(file,"rb") as f:
        for line in f:
            h.update(line)
            n+=1
            yield json.loads(line,object_pairs_hook=unique)
    require((n,h.hexdigest())==check,f"Changed uncompressed ledger {name}")


def add(r,seen,kind,times,attempts):
    missing=KEYS-set(r)
    require(not missing,f"Missing metadata {r.get('experiment_id')} {sorted(missing)}")
    key=r["experiment_id"]
    c=r["configuration"]
    require(key and key not in seen and c.get("experiment_id",key)==key,"Duplicate or mislabeled task")
    require(r["status"]=="complete" and not r["failure_reason"] and r["exit_code"] in (0,None),
            f"Incomplete task {key}")
    require(r["device"]==c.get("device","cpu") and r["device"] in ("cpu","cuda"),"Incorrect device")
    require(r["git_commit"] and r["hypothesis"] and r["artifact_path"] and r["node"],"Missing provenance")
    seen.add(key)
    if r["runtime"] is not None:
        require(math.isfinite(r["runtime"]) and r["runtime"]>=0,"Bad clock")
        times[r["device"]]+=r["runtime"]
    else:
        times["untimed"]+=1
    old=r["previous_attempts" if kind=="core" else "earlier_attempts"]
    if old:
        attempts[key]=len(old)


def check_transfer(c,sources,fits,partial=False):
    methods={"contrast","direct","state","fir","load_filter"}
    require(c["source"]=="jets" and set(sources)==methods,"Missing transferred observer")
    for method,info in sources.items():
        seed=42 if method in {"fir","load_filter"} else c["seed"]
        key=(c["train_ds"],method,seed)
        require((info["ds"],info["objective"],info["seed"])==key and
                info["env"]=="jets" and info["sensors"]=="default","Incorrect observer source")
        if not partial or key in fits:
            require(key in fits and all(info[t]==fits[key][t] for t in
                        ("state_id","anchor_id","stream_id","path","coverage","protocol")),
                    "Transferred checkpoint differs from primary fit")


def follow_up(results,main_ids,fits,parents=None):
    """Join the separately locked diagnostic without expanding an earlier family."""
    archive=results/"wave10_archive"
    folder=archive/"veto"
    path=folder/"manifest.json"
    doc=load(path)
    receipt=load(archive/"planning/veto_lock.json")
    require(doc["lock"]==receipt and (receipt["git_commit"],receipt["source_sha256"])==aux.FOLLOWUP,
            "Incorrect follow-up receipt")
    seen,times,attempts,used=set(),Counter(),{},set()
    configs={}
    for name,check in specifications(archive,"veto",doc).items():
        for r in entries(folder,name,check):
            add(r,seen,"veto",times,attempts)
            c=r["configuration"]
            require(r["device"]=="cuda" and all(r[k]==receipt[k] for k in ("git_commit","source_sha256")),
                    "Diagnostic execution mismatch")
            configs[c["scheme"],c["ds"],c["env"]]=c
            if parents is not None:
                parents[r["experiment_id"]]=(c,r["metrics"]["input_id"],r["metrics"]["sources"]["contrast"])
            for method,meta in r["metrics"]["sources"].items():
                key=(c["env"],c["train_ds"],method,42 if method=="fir" else c["seed"])
                require(key in fits and all(meta[t]==fits[key][t] for t in
                        ("state_id","anchor_id","stream_id","path","coverage","protocol","objective","sensors","env","ds","seed")),
                        "Diagnostic checkpoint differs from the original")
                used.add(key)
    require(len(seen)==len(configs)==doc["jobs"]==receipt["jobs"]==192 and len(used)==len(fits)==256
            and not seen.intersection(main_ids),"Repeated diagnostic or missing source")
    order=[configs[g,151081003+487*i,e] for g in ("low","wide","fine") for i in range(32)
           for e in ("jets","turb")]
    require(hashlib.sha256(b"".join(canonical(c) for c in order)).hexdigest()==receipt["config_sha256"],
            "Different diagnostic assignment")
    return dict(manifest=path.relative_to(results).as_posix(),jobs=len(seen),device="cuda",primary_fits=len(used),
                ids_sha256=hashlib.sha256(canonical(sorted(seen))).hexdigest(),previous_attempts=sum(attempts.values()),
                manifest_sha256=hashlib.sha256(canonical(doc)).hexdigest(),process_hours=round(times["cuda"]/3600,4),
                directional_tests=0)


def rotation(results,main_ids):
    """Track independent simulations of the constructed field, without additional tests."""
    archive=results/"wave10_archive"
    folder=archive/"shear"
    path=folder/"manifest.json"
    doc=load(path)
    receipt=load(archive/"planning/shear_lock.json")
    require(doc["lock"]==receipt and (receipt["git_commit"],receipt["source_sha256"])==aux.SHEAR,
            "Incorrect shear receipt")
    times,attempts,seen=Counter(),{},set()
    configs=[]
    for tag in ("low","wide","fine","stokes"):
        name=tag+".jsonl.gz"
        for r in entries(folder,name,specifications(archive,"shear",doc)[name]):
            add(r,seen,"shear",times,attempts)
            c=r["configuration"]
            require(r["device"]=="cuda" and c["scheme"]==tag and
                    all(r[k]==receipt[k] for k in ("git_commit","source_sha256")) and
                    r["training_seed"] is None and r["checkpoint"] is None and
                    c["evaluation"]==r["evaluation_seed"]==181083031,"Changed numerical experiment")
            configs.append(c)
    payload=json.dumps(configs,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    require(len(doc["shards"])==4 and len(seen)==doc["jobs"]==receipt["jobs"]==24 and
            not seen.intersection(main_ids) and all(key.startswith("shear_") for key in seen) and
            hashlib.sha256(payload).hexdigest()==receipt["config_sha256"],"Wrong shear assignments")
    return dict(manifest=path.relative_to(results).as_posix(),jobs=len(seen),device="cuda",
                ids_sha256=hashlib.sha256(canonical(sorted(seen))).hexdigest(),previous_attempts=sum(attempts.values()),
                manifest_sha256=hashlib.sha256(canonical(doc)).hexdigest(),process_hours=round(times["cuda"]/3600,4),
                directional_tests=0,paired_noise_histories=32)


def check_margin_parent(r,parents,proof):
    c=r["configuration"]
    require(c["parent"] in parents,"Missing veto parent")
    original,input_id,fit=parents[c["parent"]]
    bank=proof["banks"][f"{c['env']}_{c['ds']}"]
    require(input_id==r["metrics"]["parent_id"]==bank["input_id"] and
            bank["sources"]["contrast"]==fit and r["metrics"]["sources"]=={"contrast":fit} and
            r["checkpoint"]==fit["path"] and r["starts"]==bank["starts"][:16] and
            r["projected"]==bank["projected"][:16] and c["subset"]==list(range(16)) and
            all(c[k]==original[k] for k in ("env","ds","seed","train_ds","evaluation","scheme","physics")),
            "Margin assignment differs from veto inputs")


def measured(results,main_ids,parents):
    """Verify reused inputs against both parent jobs and their signed input inventory."""
    archive=results/"wave10_archive"
    folder=archive/"margin"
    path=folder/"manifest.json"
    doc=load(path)
    receipt=load(archive/"planning/margin_lock.json")
    parent_lock=(archive/"planning/veto_lock.json").read_bytes().replace(b"\r\n",b"\n")
    require(doc["lock"]==receipt and (receipt["git_commit"],receipt["source_sha256"])==aux.MARGIN and
            hashlib.sha256(parent_lock).hexdigest()==receipt["parent_sha256"],"Incorrect margin receipt")
    with gzip.open(archive/"veto/preflight.json.gz","rb") as stream:
        proof=json.loads(stream.read(),object_pairs_hook=unique)
    require(proof.pop("sha256")==hashlib.sha256(canonical(proof)[:-1]).hexdigest()==doc["parent_certificate"]
            ==load(archive/"veto/manifest.json")["input_certificate"],"Wrong veto input certificate")
    times,attempts,seen=Counter(),{},set()
    configs,subsets={},{}
    for name,check in specifications(archive,"margin",doc).items():
        for r in entries(folder,name,check):
            add(r,seen,"margin",times,attempts)
            c=r["configuration"]
            require(r["device"]=="cuda" and all(r[k]==receipt[k] for k in ("git_commit","source_sha256")),
                    "Different margin execution")
            check_margin_parent(r,parents,proof)
            subset=r["metrics"]["input_id"]
            require(subsets.setdefault((c["env"],c["ds"]),subset)==subset,"Unmatched starts across schemes")
            configs[c["scheme"],c["ds"],c["env"]]=c
    require(len(seen)==len(configs)==doc["jobs"]==receipt["jobs"]==192 and
            len(subsets)==len(set(subsets.values()))==64 and all(k.startswith("margin_") for k in seen)
            and not seen.intersection(main_ids|set(parents)),"Incorrect margin inventory")
    order=[configs[g,151081003+487*i,e] for g in ("low","wide","fine") for i in range(32)
           for e in ("jets","turb")]
    aux.validate_margin(dict(series="margin",device="cuda",jobs=order),
                        dict(series="veto",jobs=[c for c,_,_ in parents.values()]))
    require(hashlib.sha256(canonical(order)[:-1]).hexdigest()==receipt["config_sha256"],"Different margin plan")
    return dict(manifest=path.relative_to(results).as_posix(),jobs=len(seen),device="cuda",primary_fits=len(subsets),
                ids_sha256=hashlib.sha256(canonical(sorted(seen))).hexdigest(),previous_attempts=sum(attempts.values()),
                manifest_sha256=hashlib.sha256(canonical(doc)).hexdigest(),process_hours=round(times["cuda"]/3600,4),
                directional_tests=0,reused_starts=len(subsets)*16,veto_parents=len(parents))


def charge_follow_up(results, main_ids, parents):
    """Verify new inputs, reused fit identities and one record per physical assignment."""
    archive = results/"wave10_archive"
    folder = archive/"charge"
    path = folder/"manifest.json"
    doc = load(path)
    pin = load(archive/"planning/charge_lock.json")
    require(doc["lock"] == pin and (pin["git_commit"], pin["source_sha256"]) == aux.CHARGE,
            "Incorrect charge publication")
    with gzip.open(folder/"preflight.json.gz", "rb") as stream:
        proof = json.loads(stream.read(), object_pairs_hook=unique)
    require(proof.pop("sha256") == hashlib.sha256(canonical(proof)[:-1]).hexdigest() ==
            doc["input_certificate"] == aux.CHARGE_INPUT and proof["publication"] == pin,
            "Incorrect charge input certificate")
    require(proof["parents"] == dict(veto=load(archive/"veto/manifest.json")["input_certificate"],
                                     **{"return": load(archive/"return/manifest.json")["certificate"]}),
            "Charge input history differs")
    for anc in ("veto", "return"):
        data = (archive/"planning"/(anc+"_lock.json")).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(data).hexdigest() == pin[anc+"_sha256"], "Changed parent receipt")
    fits = {(c["env"], c["train_ds"], c["seed"]): fit for c, _, fit in parents.values()}
    seen, times, attempts, configs = set(), Counter(), {}, {}
    banks, starts, traces = set(), set(), set()
    for name, check in specifications(archive, "charge", doc).items():
        for r in entries(folder, name, check):
            add(r, seen, "charge", times, attempts)
            c, m = r["configuration"], r["metrics"]
            key = (c["block"], c["scheme"], c["env"])
            require(name == c["env"]+"_"+c["scheme"]+".jsonl.gz" and key not in configs
                    and r["device"] == "cuda" and r["experiment_id"].startswith("charge_")
                    and all(r[k] == pin[k] for k in ("git_commit", "source_sha256")),
                    "Different charge assignment or execution")
            configs[key] = c
            recorded = proof["banks"][f"{c['env']}_{c['ds']}"]
            fit = fits[c["env"], c["train_ds"], c["seed"]]
            require(m["sources"] == {"contrast": fit} and fit == recorded["sources"]["contrast"]
                    and r["checkpoint"] == fit["path"] and m["input_id"] == recorded["input_id"]
                    and r["starts"] == recorded["starts"] and r["projected"] == recorded["projected"]
                    and m["trace"] not in traces, "Incorrect charge policy or input provenance")
            banks.add(recorded["input_id"])
            starts.update((c["env"], v) for v in r["starts"])
            traces.add(m["trace"])
    require(len(seen) == len(configs) == doc["jobs"] == pin["jobs"] == 192
            and len(banks) == len(fits) == 64 and len(starts) == 1024
            and not seen.intersection(main_ids | set(parents)), "Incorrect charge inventory")
    order = [configs[i, g, e] for indices, schemes in
             (([0], ("low", "wide", "fine")), (range(1, 32), ("fine", "wide", "low")))
             for g in schemes for i in indices for e in ("jets", "turb")]
    aux.validate_charge(dict(series="charge", device="cuda", jobs=order),
                        dict(series="veto", jobs=[c for c, _, _ in parents.values()]))
    require(hashlib.sha256(canonical(order)[:-1]).hexdigest() == pin["config_sha256"],
            "Different charge plan")
    return dict(manifest=path.relative_to(results).as_posix(), jobs=len(seen), device="cuda",
                primary_fits=len(fits), ids_sha256=hashlib.sha256(canonical(sorted(seen))).hexdigest(),
                previous_attempts=sum(attempts.values()), manifest_sha256=hashlib.sha256(canonical(doc)).hexdigest(),
                process_hours=round(times["cuda"]/3600, 4), directional_tests=0, fresh_starts=len(starts))


def jets_precision(results, main_ids):
    """Keep the precision study separate from all directional comparisons."""
    archive = results/"wave10_archive"
    folder = archive/"jets_precision"
    path = folder/"manifest.json"
    source = load(archive/"planning/jets_precision_lock.json")
    doc = load(path)
    clear = dict(doc["clearance"])
    sha = lambda obj: hashlib.sha256(canonical(obj)[:-1]).hexdigest()
    require(clear.pop("sha256") == sha(clear) and source == doc["lock"] == clear["publication"] and
            clear["unique"] == 337920 and clear["earlier"] == doc["prior"] == 76488 and
            clear["streams"] == 262400 and len(clear["prepare"]) == len(set(clear["prepare"])) == 320 and
            (source["git_commit"], source["source_sha256"]) == aux.JETS_PRECISION and
            source["config_sha256"] == aux.JETS_PLAN and source["jobs"] == 640 and source["blocks"] == 320,
            "Unregistered Jets trial")
    require(set(source["earlier"]) == {"return", "veto", "charge"} and
            source["earlier"]["charge"] == aux.CHARGE_INPUT, "Invalid parent inventory")
    for study, code in source["earlier"].items():
        with gzip.open(archive/study/"preflight.json.gz", "rb") as stream:
            older = json.load(stream, object_pairs_hook=unique)
        require(older.pop("sha256") == code == sha(older), "Different antecedent inputs")
    times, attempts, seen = Counter(), {}, set()
    tags = [f"blocks_{i:03d}" for i in range(0, 320, 32)]
    require(set(doc["files"]) == set(tags), "Incomplete precision ledger")
    stages = [[], []]
    aborted = 0
    for tag in tags:
        shard = doc["files"][tag]
        require(hashlib.sha256((folder/(tag+".npz")).read_bytes()).hexdigest() == shard["observations"],
                "Changed precision measurements")
        for j, r in enumerate(entries(folder, tag+".jsonl.gz", (64, shard["ledger"]))):
            add(r, seen, "jets_precision", times, attempts)
            c, m = r["configuration"], r["metrics"]
            stage = stages[j % 2]
            block = len(stage)
            require((r["git_commit"], r["source_sha256"]) == aux.JETS_PRECISION and
                    r["device"] == ("cuda" if j % 2 else "cpu") and c["block"] == block and
                    (r["dataset_seed"], r["training_seed"], r["evaluation_seed"]) ==
                    (c["ds"], c["seed"], c["evaluation"]) and r["environment"] == "jets" and
                    c["preregistration"]["protocol"] == source["protocol_sha256"], "Unmatched Jets job")
            stage.append(c)
            if j % 2:
                require(m["prepare_id"] == clear["prepare"][block], "Different prepared data")
                aborted += int(m["numerical_abort"] is not None)
            else:
                require(sha(m) == clear["prepare"][block], "Edited input ledger")
    require(len(seen) == 640 and not seen.intersection(main_ids) and not times["untimed"] and
            sha(stages[0]+stages[1]) == aux.JETS_PLAN, "Incorrect Jets precision inventory")
    return dict(manifest=path.relative_to(results).as_posix(), jobs=len(seen), by_device=dict(cpu=320,cuda=320),
                ids_sha256=hashlib.sha256(canonical(sorted(seen))).hexdigest(), numerical_aborts=aborted,
                previous_attempts=sum(attempts.values()), manifest_sha256=hashlib.sha256(canonical(doc)).hexdigest(),
                process_hours={k: round(times[k]/3600, 4) for k in ("cpu", "cuda")}, directional_tests=0,
                fresh_starts=81920, independent_blocks=320, upper_limits=1)


def native_follow_up(results,main_ids):
    """Link the reused controllers to the checked bank list. The numerical reader traces their parents."""
    archive = results/"wave10_archive"
    folder = archive/"cg_veto"
    path = folder/"manifest.json"
    doc = load(path)
    pin = load(archive/"planning/cg_veto_overlap_lock.json")
    with gzip.open(folder/"preflight.json.gz","rt",encoding="utf8") as stream:
        receipt = json.load(stream,object_pairs_hook=unique)
    book = receipt["study"]
    sha = lambda a:hashlib.sha256(canonical(a)[:-1]).hexdigest()
    require(pin==doc["lock"]==receipt["lock"] and (pin["git_commit"],pin["source_sha256"])==aux.CG_VETO
            and pin["strict_lock"]==load(archive/"planning/cg_veto_lock.json")
            and pin["strict_lock"]["config_sha256"]==pin["config_sha256"]==aux.CG_VETO_PLAN
            and pin["plan_id"]==book["plan"] and pin["jobs"]==doc["jobs"]==576
            and receipt["id"]==doc["preflight_sha256"]==sha(book)==
            "0a4c1e0c88194dce0d89ceddb1f6a2ded8d323a329fed3a5ebf3ddefbb9f7414",
            "Wrong external rerun labels or historical fingerprints")
    require(book["historically_disjoint"] is False and len(book["historical_matches"])==2
            and book["old"]==47808 and book["fresh"]==24576 and len(book["roster"])==96
            and book["parent"]==hashlib.sha256((archive/"cg_blocks/manifest.json").read_bytes()).hexdigest(),
            "Incomplete field audit")
    seen,attempts,times,order,refs = set(),{},Counter(),[],{}
    envs = ("cg_burgers","cg_ac","cg_ks")
    names = ("contrast","state","direct","fir","adaptive_linear","field")
    files = specifications(archive,"cg_veto",doc)
    require(set(files)=={e+".jsonl.gz" for e in envs},"Missing external task")
    for i,env in enumerate(envs):
        name = env+".jsonl.gz"
        require(files[name][0]==192,"External task size")
        for j,r in enumerate(entries(folder,name,files[name])):
            add(r,seen,"cg_veto",times,attempts)
            c,m = r["configuration"],r["metrics"]
            block,k = divmod(j,6)
            ds,bank = 416701+257*block,425309+101*block
            grant = book["roster"][f"{env}_{ds}"]
            model = grant["models"][names[k]]
            require((r["git_commit"],r["source_sha256"])==aux.CG_VETO and r["device"]=="cpu"
                    and r["dataset_seed"]==c["ds"]==ds and r["training_seed"]==c["seed"]
                    and r["test_seed"]==c["bank"]==grant["bank"]==bank and r["environment"]==c["env"]==env
                    and r["evaluation_seed"]==c["evaluation_seed"]==grant["obs"] and c["block"]==block
                    and c["method"]==names[k] and m["models"]==model and m["inputs"]==sha(grant["inputs"])
                    and m["replays"]==4 and m["preflight"]==receipt["id"]
                    and r["checkpoint"]==(model["observer_id"] or model["dynamics_id"] or model["anchor_id"])
                    and sha(r["outcomes"])==r["endpoints_id"],"Mismatched native assignment")
            z = sha(r["outcomes"]["zero"])
            require(refs.setdefault((env,ds),z)==z,"Inconsistent native zero path")
            order.append((j,i,c))
    require(len(seen)==576 and len(refs)==96 and not seen.intersection(main_ids)
            and not times["untimed"] and sha([c for _,_,c in sorted(order)])==aux.CG_VETO_PLAN,
            "External cohort or order changed")
    return dict(manifest=path.relative_to(results).as_posix(),jobs=576,device="cpu",
                ids_sha256=hashlib.sha256(canonical(sorted(seen))).hexdigest(),
                previous_attempts=sum(attempts.values()),manifest_sha256=hashlib.sha256(canonical(doc)).hexdigest(),
                process_hours=round(times["cpu"]/3600,4),directional_tests=0,assigned_resets=24576,
                reused_fit_groups=96,prior_f32_matches=2,prior_f64_matches=0,historically_disjoint=False)


def index(results,partial=False):
    main=load(results/"wave10_manifest.json")
    a=results/"wave10_archive"
    require(main["base"]==BASE and not main["failed"] and main["running_count"]==0,"Unfinished primary series")
    if not partial:
        require(main["status"]=="final" and main["jobs"]==32642,"Core publication is pending")
    seen=set()
    fits={}
    frozen={}
    parents={}
    times,attempts,devices=Counter(),{},Counter()
    for file,v in main["files"].items():
        require(file.startswith("wave10_archive/records/"),"Unexpected primary record")
        for r in entries(results,file,(v["records"],v["uncompressed_sha256"])):
            if Path(file).name=="protocols.jsonl.gz":
                continue
            add(r,seen,"core",times,attempts)
            c=r["configuration"]
            if (c.get("env") in ("jets","turb") and c.get("sensors")=="default" and
                c.get("preregistration",{}).get("phase") in {"replica_observer","replica_fir"}):
                ident=(c["ds"],c["objective"],c["seed"])
                if c["env"]=="jets":
                    require(ident not in fits,"Duplicate transferred fit")
                    fits[ident]=r["metrics"]
                if c["objective"] in ("fir","state","contrast","direct"):
                    key=(c["env"],*ident)
                    require(key not in frozen,"Repeated diagnostic source")
                    frozen[key]=r["metrics"]
            devices[r["device"]]+=1
    require(set(attempts)==set(main["prior_attempts"]) and len(seen)==main["jobs"],"Primary manifest differs")
    primary=set(seen)
    cfg="planning/supplements.jsonl.gz"
    groups=aux.recorded(a/cfg)
    todo={c["experiment_id"]:(STUDIES[g["series"]],g["source"],c) for g in groups for c in g["jobs"]}
    details={}
    for k,n in COMPONENTS.items():
        m="step_manifest.json" if k=="failure" else "manifest.json"
        path=a/k/m
        if partial and not path.is_file():
            continue
        doc=load(path)
        if not partial:
            require(doc["jobs"]==n,f"Study {k} is incomplete")
        files=specifications(a,k,doc)
        ids=[]
        for name,check in files.items():
            for r in entries(a/k,name,check):
                add(r,seen,k,times,attempts)
                key=r["experiment_id"]
                require(key in todo,"Unknown auxiliary job")
                kind,source,c=todo.pop(key)
                require(k==kind and c==r["configuration"] and all(r[u]==v for u,v in source.items()),
                        f"Source or assignment differs at {key}")
                if k=="signed_replay":
                    parents[key]=(c["env"],c["ds"],c["checkpoint"],r["trace_validation"]["trace_sha256"])
                if k=="resolution":
                    require(c["parent"] in parents and parents[c["parent"]]==(
                        c["env"],c["ds"],c["checkpoint"],r["parent_trace_sha256"]),
                        "Resolution replay has a different action source")
                if k=="persistence":
                    check_transfer(c,r["metrics"]["sources"],fits,partial)
                elif "source" in c:
                    require(c["source"] in primary,"Unlinked historical controller")
                if k=="ridge" and c["kind"]=="ridge":
                    require(c["fit"] in ids and c["baseline"]["experiment_id"]==c["source"],
                            "Missing ridge calibration or baseline")
                if k=="kernel" and c["kind"]=="kernel":
                    require(len(c["parents"])==2 and all(parent["experiment_id"] in primary
                            for parent in c["parents"]),"Missing original KS observer run")
                if k=="crossflow":
                    require(c["parent"] in seen,"Missing original phase cell")
                devices[r["device"]]+=1
                ids.append(key)
        require(len(ids)==doc["jobs"],"Incorrect job count")
        details[k]=dict(manifest=path.relative_to(results).as_posix(),jobs=len(ids),shards=len(files),
                        manifest_sha256=hashlib.sha256(canonical(doc)).hexdigest(),
                        ids_sha256=hashlib.sha256(canonical(sorted(ids))).hexdigest())
    if not partial:
        require(len(fits)==160 and len(parents)==64 and len(seen)==40112 and not todo
                and devices=={"cuda":9603,"cpu":30509},
                "Incomplete integrated ledger")
    extra,veto_parents={},{}
    if not partial or (a/"veto/manifest.json").is_file():
        extra["veto"]=follow_up(results,seen,frozen,veto_parents)
    if not partial or (a/"shear/manifest.json").is_file():
        extra["shear"]=rotation(results,seen)
    if not partial or (a/"margin/manifest.json").is_file():
        extra["margin"]=measured(results,seen,veto_parents)
    if not partial or (a/"charge/manifest.json").is_file():
        extra["charge"]=charge_follow_up(results,seen,veto_parents)
    if not partial or (a/"jets_precision/manifest.json").is_file():
        extra["jets_precision"]=jets_precision(results,seen|set(veto_parents))
    if not partial or (a/"cg_veto/manifest.json").is_file():
        extra["cg_veto"]=native_follow_up(results,seen|set(veto_parents))
    return dict(complete=not partial,scope="Unique jobs, including training and shared inputs. "
                "Repeat evaluations are dependent. Timing sums concurrent process wall times.",
                core=len(primary),supplementary=len(seen)-len(primary),jobs=len(seen),
                unfinished_supplements=len(todo),by_device=dict(devices),
                previous_attempts=sum(attempts.values()),jobs_retried=len(attempts),
                process_hours={k:round(times[k]/3600,4) for k in ("cpu","cuda")},
                untimed_jobs=times["untimed"],auxiliary_assignment="wave10_archive/"+cfg,
                auxiliary_sha256=aux.EXPECTED,additional_manifests=details,follow_up=extra,
                total_including_follow_up=len(seen)+sum(v["jobs"] for v in extra.values()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--partial",action="store_true",help="Inventory the currently released ledgers without writing")
    mode.add_argument("--attach",action="store_true",help="Add a completed index to the main manifest")
    args=parser.parse_args()
    record=index(args.results,args.partial)
    path=args.results/"wave10_manifest.json"
    main=load(path)
    if args.attach:
        main["integrated"]=record
        tmp=path.with_suffix(".json.indexing")
        with tmp.open("x",encoding="utf-8",newline="\n") as f:
            json.dump(main,f,indent=2,allow_nan=False)
            f.write("\n")
        tmp.replace(path)
    elif not args.partial:
        require(main.get("integrated")==record,"Integrated publication index differs")
    print(json.dumps(record,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
