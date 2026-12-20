"""Count work and training provenance without touching any confirmation directory."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re

from pde_wm.wave10.common import sha
from pde_wm.wave10_risk_io import ROOT,entries,read,digest
from paper.wave10.review.risk_tables import require,write_table

# An exact allow-list prevents future versions and the blind family from being read.
REGISTRY={
    "v1":"exact smoke",
    "v2":"trial",
    "v2b":"trial calib labels factors valuelabels refine",
    "v3":"tune cgtrial references cgdev gatetrial planning planningtrial otrial kstrial ksdev oracle gates",
    "v4":"modepilot fieldmodes fittrial modes preparetrial",
    "v5":"phase transportfit phasefine phasetrial",
    "v6":"jump jumpfine jumptrial",
    "v7":"coverage covtrial",
    "v8":"fieldtrial riccheck history rictrial histtrial fieldpulse",
    "v9":"banktrial bankload senstrain sensx",
    "v11":"modeltrial crossmodel",
    "v12":"dirtrial direction",
}
DEVELOPMENT={v+"/"+name for v,val in REGISTRY.items() for name in val.split()}
TRAINING={"v2b/labels","v2b/valuelabels","v2b/calib","v3/tune","v2b/factors","v9/senstrain"}
MODELS=ROOT/"estimators/h126"


def evidence(record):
    if not record or "inputs" not in record:
        return None
    q=record["inputs"]
    need={"raw_initial","initial","forcing","drive","noise"}
    require(need.issubset(q) and digest(q)==record["input_id"],"physical parent receipt")
    return dict(initial=q["raw_initial"],projected=q["initial"],forcing=q["forcing"],
                drive=q["drive"],noise=q["noise"],seed=record["seed"],
                starts=digest(record["starts"]),projections=digest(record["projected"]),
                used=len(record["starts"]))


def matching(groups):
    """Cross-reference the saved simulator input identities with the pre-outcome reservation."""
    from scripts.register_wave10_risk import audit_history,LOCK
    h=audit_history()
    require(digest(h)==read(LOCK)["history"],"reservation change")
    bank=defaultdict(list)
    for r in h["rows"]:
        section=r["parts"]
        if not all(k in section for k in ("raw_bank","projected_bank","forcing_bank","noise_bank","drive_bank")):
            continue
        key=tuple(section[k][0] for k in ("raw_bank","projected_bank","forcing_bank","drive_bank","noise_bank"))
        bank[(r["env"],)+key].append(r)
    rows=[]
    for group,g in groups.items():
        for job in g["jobs"]:
            c=job["config"]
            if c["env"] not in ("turb","jets") or c["stage"]=="refit":
                continue
            ev=job["bank"]
            key=(c["env"],)+tuple(ev[k] for k in ("initial","projected","forcing","drive","noise"))
            n=ev["used"]
            possible=[]
            for r in bank[key]:
                inputs=r["parts"]
                seeds={tuple(v) for v in r["seeds"]}
                if ({("initial",c["initial"],c["initial"]),("sensor_noise",c["noise"],c["noise"])}<=seeds and
                     ev["seed"]==c["noise"] and digest(inputs["raw"][:n])==ev["starts"] and
                     digest(inputs["projected"][:n])==ev["projections"]):
                    possible.append(r["id"])
            rows.append(dict(group=group,job=job["job"],env=c["env"],n=n,initial=c["initial"],
                             noise=c["noise"],id=job["input_id"],matches=len(possible),
                             matched_assignments="|".join(possible)))
    return rows


def export_attempt(attempt):
    """Keep the attempt chain and a digest of diagnostics. Host paths stay in the original log."""
    out=dict(attempt)
    if "error" in out:
        err=out.pop("error")
        out["diagnostic_sha256"]=digest(err)
        out["cause"]=("Missing ControlGym preregistration in the isolated source archive"
                      if out.get("type")=="FileNotFoundError" and "WAVE10_CG_BLOCKS_PREREGISTRATION.md" in str(err)
                      else "Diagnostic retained with the worker receipt")
    return out


def checked(name):
    require(name in DEVELOPMENT,"not an approved development panel")
    v,g=name.split("/")
    path=ROOT/v/g
    prefix=v+"_"+g
    marks=sorted(p for p in (ROOT/"logs").glob(prefix+"*.exit")
                 if re.fullmatch(prefix+r"(r[0-9]+)?\.exit",p.name))
    require(bool(marks),"no parent termination "+name)
    exits={p.stem:p.read_text().strip() for p in marks}
    good=any(q.split()[0]=="0" for q in exits.values())
    plan=read(path/"plan.json")
    require((g==plan["group"]) and (good==(name!="v2/trial")),"unfinished "+name)
    out=dict(exits=exits,revision=plan["git"],plan=sha(path/"plan.json"),
             requested=len(plan["jobs"]),jobs=[])
    if not good:
        require(not list(path.glob("*/attempt_*")),"unexpected old attempt")
        out.update(aborted_before_launch=True)
        return out
    for c,p,chain in entries(path,plan["git"]):
        m=read(p/"summary.json")
        proof=m.get("source",{})
        receipt=dict(job=p.parent.name,config=c,attempts=[export_attempt(x) for x in chain],
                     input_id=proof.get("input_id",m.get("input_hash")),
                     bank=evidence(proof),
                     inputs=digest(proof or m.get("inputs",m.get("fingerprint"))),
                     weights=digest(m.get("weights",m.get("models",m.get("anchor")))),
                     periods=m.get("period_steps"),rk4=m.get("rk4_steps"),
                     output_bytes=(p/"records.pt").stat().st_size)
        if "solver" in m and receipt["periods"] is not None and "substeps" in m["solver"]:
            measured=m["solver"]["substeps"]*receipt["periods"]
            require(receipt["rk4"] in (None,measured),"solver mismatch")
            receipt["rk4"]=measured
        if c["stage"]=="refit":
            receipt.update(training_times=m.get("times"),stream=digest(m.get("stream")))
        out["jobs"].append(receipt)
    return out


def summarize(groups):
    for name,data in groups.items():
        blocks=defaultdict(list)
        for row in data["jobs"]:
            c=row["config"]
            blocks[c["env"],c.get("proposal",""),c["stage"]].append(row)
        for (env,prop,stage),q in sorted(blocks.items()):
            trials=[x for j in q for x in j["attempts"]]
            devices=set(x.get("device") for x in trials if x.get("device"))
            require(len(devices)==1,"heterogeneous device")
            require(all("seconds" in x for x in trials),"unmeasured attempt")
            yield dict(group=name,env=env,proposal=prop,stage=stage,completed=len(q),attempts=len(trials),
                       failures=len(trials)-len(q),device=next(iter(devices)),
                       periods=sum(j["periods"] for j in q) if all(j["periods"] is not None for j in q) else None,
                       rk4_steps=sum(j["rk4"] for j in q) if all(j["rk4"] is not None for j in q) else None,
                       seconds=sum(x["seconds"] for x in trials),
                       peak_mib=max(x.get("peak_bytes",0) for x in trials)/2**20,
                       record_bytes=sum(j["output_bytes"] for j in q))


def training(groups):
    models=read(MODELS/"models.json")
    calib=read(MODELS/"calibration.json")
    match=read(MODELS/"match.json")
    require(models.keys()==calib.keys()==match.keys(),"estimator sets")
    for name,x in models.items():
        c=calib[name]
        e,prop=name.split("_")
        require(c["models"]==sha(MODELS/"models.json"),"calibration dependencies")
        require(len(set(x["starts"]))==192 and len(set(c["starts"]))==192 and
                not set(x["starts"])&set(c["starts"]),"training versus calibration")
        for head,h in x["weights"].items():
            require(sha(MODELS/(name+"_"+head+".npz"))==h,"weight change")
        for panel,records in (("v2b/labels",x["training"]),("v2b/calib",c["calibration"])):
            want={r["job"]:r for r in groups[panel]["jobs"]
                  if (r["config"]["env"],r["config"]["proposal"])==(e,prop)}
            require(len(want)==len(records)==3,"block count")
            for j in records:
                r=want.pop(j["label"])
                require(r["config"]==j["config"] and r["input_id"]==j["input"] and
                        r["attempts"][-1]["records"]==j["sha"],"label change")
        # The match asset stores hashes of the actual tuning trajectories.
        tuning=[r["attempts"][-1]["records"] for r in groups["v3/tune"]["jobs"]
                if (r["config"]["env"],r["config"]["proposal"])==(e,prop)]
        require(len(tuning)==3 and set(tuning)==set(match[name]["inputs"]),"tuning data")
        for method,info in sorted(c["estimates"].items()):
            yield dict(env=e,proposal=prop,bundle_seconds=x["training_seconds"],
                       rule=method,**info,**{k:match[name][k] for k in ("rate","scale","threshold")})


def collect(out,training_only=False):
    groups={k:checked(k) for k in sorted(TRAINING if training_only else DEVELOPMENT)}
    out.mkdir(parents=True,exist_ok=False)
    write_table(out/"work.csv",summarize(groups))
    write_table(out/"calibration.csv",training(groups))
    pairs=matching(groups)
    write_table(out/"development_inputs.csv",pairs)
    missing=[q["job"] for q in pairs if not q["matches"]]
    print("physical assignments",len(pairs),"unmatched",len(missing),missing[:6],flush=True)
    obj=dict(groups=groups,assets={p.name:sha(p) for p in sorted(MODELS.iterdir()) if p.is_file()})
    payload=json.dumps(obj,allow_nan=False,sort_keys=True,separators=(",",":")).encode()
    with (out/"receipts.json.gz").open("xb") as f:
        f.write(gzip.compress(payload,mtime=0))
    print("checked",len(groups),"panels",sum(len(d["jobs"]) for d in groups.values()),"jobs",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--training-only",action="store_true")
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    collect(args.out,args.training_only)
