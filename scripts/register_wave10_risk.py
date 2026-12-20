"""Register the fresh family and open it jointly after verifying all assigned receipts."""
import argparse
import datetime
import json
import os
from pathlib import Path
import re
import torch
from pde_wm import wave10_risk_assignment as design, wave10_risk_refit as refit
from pde_wm.wave10.common import sha
from pde_wm.wave10_risk_io import ROOT, entries, read, digest
from scripts import check_wave10_risk_overlap as index
from scripts.audit_wave10_risk_inputs import RESERVED, schedule

BASE=ROOT/design.VERSION
SOURCE=Path(__file__).resolve().parents[1]
REG=BASE/"registration"
LOCK=REG/"lock.json"
INPUT=REG/"inputs.json"
RELEASE=REG/"release.json"
PRIOR="e7f564d694e866b123521877ae3e4e1c840c4c99151525e866c242da6ef70b36"
PROTOCOL="docs/WAVE10_RISK_PREREGISTRATION.md"
REQUIRED=(PROTOCOL,"scripts/release_wave10_risk.py","paper/wave10/review/risk_inference.py",
          "scripts/run_wave10_risk.py","scripts/register_wave10_risk.py")
ASSIGNED=design.JOBS


def need(ok,why):
    if not ok:
        raise ValueError(why)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def create(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    body=json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n"
    with path.open("x",encoding="utf8",newline="\n") as f:
        f.write(body)


def revision():
    val=os.environ["RISK_COMMIT"]
    need(re.fullmatch("[0-9a-f]{40}",val) and SOURCE==(ROOT/"src"/val).resolve(),
         "Require archived source for the specified revision")
    need(__debug__,"Assertions required")
    return val


def proof(group,expected):
    prefix=design.VERSION+"_"+group
    marks=[p for p in (ROOT/"logs").glob(prefix+"*.exit")
           if re.fullmatch(prefix+r"(r[0-9]+)?\.exit",p.name)]
    need(marks and any(p.read_text().split()[:1]==["0"] for p in marks),"No successful close "+group)
    ready=entries(BASE/group,expected)
    need(digest([c for c,_,_ in ready])==digest(design.config(group)), "Mismatched schedule")
    return ready


def inputs_and_sources():
    files={p.relative_to(SOURCE).as_posix():sha(p) for name in ("pde_wm","scripts","paper/wave10/review")
           for p in sorted((SOURCE/name).rglob("*.py")) if p.is_file()}
    files[PROTOCOL]=sha(SOURCE/PROTOCOL)
    need(all(k in files for k in REQUIRED),"Missing protocol, analysis or source")
    assets={p.name:sha(p) for p in sorted(design.control.MODELS.iterdir()) if p.is_file()}
    need("models.json" in assets and "calibration.json" in assets,"Missing training heads")
    groups={}
    for name in ("v2b/valuelabels","v2b/factors","v9/senstrain"):
        path=ROOT/name
        plan=read(path/"plan.json")
        samples=entries(path,plan["git"])
        groups[name]=dict(revision=plan["git"],plan=sha(path/"plan.json"),
                          artifacts=[s[-1]["records"] for c,p,s in samples])
    return dict(files=files,assets=assets,training=groups)


def audit_history():
    need(sha(RESERVED)==PRIOR,"Changed development input index")
    h=index.load_history(RESERVED)
    need(not h["replay_failures"],"Unresolved input reconstruction")
    seen=set()
    for c in design.config("banktrial"):
        key=(c["env"],c["initial"],c["noise"],c["bank_n"],c["bank_horizon"])
        if key in seen:
            continue
        seen.add(key)
        row=refit.assigned_bank(*key,"dev/banktrial/"+key[0],"development")
        index.verify_evaluation(row,design.H)
        h["rows"].append(index._assignment(row))
    need(len(seen)==2,"Missing final pilot")
    h["coverage"]=index._coverage(h)
    return h


def freeze():
    git=revision()
    need(not LOCK.exists() and not design.TRAINING.exists() and
         all(not (BASE/k).exists() for k in ASSIGNED),"Late or repeated registration")
    h=audit_history()
    need(not index.check_seed_plan(schedule(),h),"A planned stream overlaps")
    sources=inputs_and_sources()
    planned={}
    for group in ASSIGNED:
        jobs=design.config(group)
        need(len(jobs)==len(set(map(digest,jobs))),"Repeated assignment")
        path=REG/(group+".json")
        create(path,dict(group=group,git=git,jobs=jobs))
        planned[group]=dict(size=len(jobs),sha=sha(path),digest=digest(jobs))
    create(REG/"sources.json",sources)
    lock=dict(revision=git,registered=now(),history=digest(h),reservations=PRIOR,seed_plan=digest(schedule()),
              sources=sha(REG/"sources.json"),assignments=planned,protocol=sha(SOURCE/PROTOCOL),
              version=design.VERSION,pytorch=str(torch.__version__),rng="torch_cpu")
    create(LOCK,lock)
    print("registered",sha(LOCK),planned,flush=True)


def validate(source=False):
    lock=read(LOCK)
    need(lock["revision"]==revision() and lock["version"]==design.VERSION and
         lock["pytorch"]==str(torch.__version__),"Revision or runtime drift")
    need(lock["seed_plan"]==digest(schedule()) and lock["sources"]==sha(REG/"sources.json") and
         lock["protocol"]==sha(SOURCE/PROTOCOL),"Protocol drift")
    if source:
        need(inputs_and_sources()==read(REG/"sources.json"),"Code, model or training drift")
    return lock


def guard(root,group,jobs):
    lock=validate(True)
    need(root==BASE/group and group in ASSIGNED,"Wrong family directory")
    path=REG/(group+".json")
    need(sha(path)==lock["assignments"][group]["sha"] and jobs==read(path)["jobs"],
         "Roster differs from registration")
    need(not RELEASE.exists(),"Family already opened")
    if group in ("deposit","retrain"):
        need(not INPUT.exists(),"Input generation has already closed")
    if group=="deposit":
        need(not (BASE/"retrain").exists(),"Refitting has started")
    if group=="retrain":
        proof("deposit",lock["revision"])
    if group=="examine":
        audit=read(INPUT)
        need(audit["lock"]==sha(LOCK) and audit["pass"] and
             audit["history"]==lock["history"],"An input check did not pass")
    return admission(group)


def admission(group):
    return digest(dict(lock=sha(LOCK),plan=sha(REG/(group+".json")),
                       actual=sha(INPUT) if group=="examine" else None))


def authorize_worker(folder,c):
    """Require admission before touching data or initializing any training process."""
    root=folder.parent.parent
    group=root.name
    need(os.environ.get("RISK_PARENT")==str(os.getppid()) and os.environ.get("RISK_ADMISSION")
         and c.get("role")=="confirmation","No admitted parent")
    need(root==BASE/group and group in ASSIGNED and not RELEASE.exists(),"Unauthorized family path or stage")
    lock=validate()
    need(re.fullmatch(r"attempt_[0-9]{3}",folder.name) and not (folder/"status.json").exists(),
         "Cannot reuse an attempt directory")
    need(os.environ["RISK_ADMISSION"]==admission(group),"Stale admission")
    plan=root/"plan.json"
    need(sha(plan)==lock["assignments"][group]["sha"],"Invalid plan bytes")
    label=folder.parent.name
    m=re.fullmatch(group+r"_([0-9]{4})_([0-9a-f]{10})",label)
    need(m and m[2]==digest(c)[:10] and read(plan)["jobs"][int(m[1])]==c,"Mismatched job")
    if group=="examine":
        audit=read(INPUT)
        need(audit["pass"] and audit["lock"]==sha(LOCK) and audit["history"]==lock["history"],
             "Bad actual-input evidence")
    else:
        need(not INPUT.exists() and not (BASE/"examine").exists(),"Training has closed")
        if group=="deposit":
            need(not (BASE/"retrain").exists(),"Started refitting")
        else:
            need((BASE/"deposit"/"plan.json").is_file(),"No preparation plan")


def actual():
    lock=validate(True)
    need(not (BASE/"examine").exists() and not INPUT.exists(),"Outcome work started or repeated audit")
    h=audit_history()
    need(digest(h)==lock["history"],"Changed input history")
    rows=[]
    tr={}
    for group in ("deposit","retrain"):
        for c,p,_ in proof(group,lock["revision"]):
            folder=design.TRAINING/"matched"/(c["env"]+"_d"+str(c["ds"]))
            m=read(p/"summary.json")
            need(m["config"]==c,"Changed training config")
            if group=="deposit":
                need(m==read(folder/"ready.json"),"Changed anchor receipt")
            else:
                need(m==read(folder/"trained.json") and sha(folder/"ready.json")==m["ready"],
                     "Changed fit receipt")
                v=refit.training_row(design.TRAINING,c["env"],c["ds"],"confirmation_train")
                rows.append(index.project_training(v,[design.TRAINING/"data"]))
                tr[c["ds"]]=m
    from pde_wm import wave10_veto as veto
    from pde_wm.wave10_risk_expected import expected
    claims={}
    for spec in schedule():
        r=refit.assigned_bank(spec["env"],spec["initial"],spec["noise"],design.N,design.H,
                              spec["id"],"confirmation")
        replay=index.verify_evaluation(r,design.H)
        rows.append(r)
        m=tr[spec["ds"]]
        need(m["config"]==design.training(spec,"fit"),"Fit changed")
        bank,identity=veto.inputs(spec["env"],spec["initial"],spec["noise"],design.N,design.H)
        need(identity==r["proof"],"Inconsistent parent")
        # Independent arithmetic for every intervened and sliced input. Do not touch the simulator.
        expected_jobs={digest(c):digest(expected(c,bank,identity)) for c in design.inventory(spec)}
        need(len(expected_jobs)==24,"Incomplete condition audit")
        claims[spec["id"]]=dict(proof=r["proof"],expected=expected_jobs,replay=replay,
            anchor=m["anchor"],stream=m["stream"],
            weights={k:v["state_id"] for k,v in m["models"].items()},model_files=m["models"])
        print("checked training and physical input",spec["id"],flush=True)
    report=index.audit(rows,h)
    clean=report["status"]=="no_match_in_checked_inputs" and not report["assignment_gaps"]
    payload=dict(locked=lock["registered"],lock=sha(LOCK),history=digest(h),report=report,claims=claims,
                 **{"pass":clean})
    create(INPUT,payload)
    print("assigned",len(claims),report["status"],"actual",report["counts"],flush=True)
    need(clean,"Check the input audit before proceeding. No post-outcome exclusions.")


def validate_claim(c,meta,claim):
    """Only called inside a worker or after release."""
    proof=meta["source"]
    parent=claim["proof"]
    need(proof["input_id"]==parent["input_id"] and proof["inputs"]==parent["inputs"] and
         proof["starts"]==parent["starts"][:c["n"]] and proof["projected"]==parent["projected"][:c["n"]],
         "Out-of-bank initial condition or changed forcing/noise")
    if (c["n"],c["horizon"])!=(design.N,design.H):
        need(proof.get("subset")==[0,c["n"],c["horizon"]] and proof["parent_shape"]==[design.N,design.H],
             "Invalid subset")
    need(meta["weights"]==claim["weights"] and list(meta["fit"])==c["refit"],"Wrong fitted controller")


def job_check(c,meta):
    if c.get("role")!="confirmation" or c["stage"]=="refit":
        return
    label="refit_{}_{:02d}".format(c["env"],c["fit"])
    claim=read(INPUT)["claims"][label]
    validate_claim(c,meta,claim)
    validate_expected(c,meta,claim["expected"])


def validate_expected(c,meta,expected_jobs):
    code=digest(c)
    received=dict(configuration=code,**{k:meta[k] for k in ("source","fit","solver","hashes")})
    need(expected_jobs.get(code)==digest(received),"Changed subset, solver, antenna, readout, forcing, layout or noise")


def open_family():
    lock=validate(True)
    need(read(INPUT)["pass"] and read(INPUT)["lock"]==sha(LOCK),"Input receipt invalid")
    # No summary or tensor is deserialized by proof(). All final hashes are checked.
    items={k:proof(k,lock["revision"]) for k in ASSIGNED}
    result={}
    for group,group_items in items.items():
        path=BASE/group/"plan.json"
        need(sha(path)==lock["assignments"][group]["sha"],"Plan bytes differ from lock")
        result[group]=digest([(p.parent.name,s) for c,p,s in group_items])
    receipt=dict(lock=sha(LOCK),inputs=sha(INPUT),groups=result)
    if RELEASE.exists():
        need(read(RELEASE)["proof"]==receipt,"Receipt drift after release")
    else:
        create(RELEASE,dict(opened=now(),proof=receipt))
    print("verified release",sha(RELEASE),flush=True)
    return items["examine"]


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","actual","release"))
    args=cli.parse_args()
    {"freeze":freeze,"actual":actual,"release":open_family}[args.action]()
