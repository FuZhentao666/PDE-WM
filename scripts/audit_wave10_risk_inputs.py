"""Reserve all development inputs and check future seed assignments without reading outcomes."""
import argparse
import json
from pathlib import Path
from scripts import check_wave10_risk_overlap as overlap
from scripts.run_wave10_risk import roster
from pde_wm.wave10_risk_io import ROOT,digest
from pde_wm.wave10_risk_refit import assigned_bank,training_row,OUT
from pde_wm.wave10.common import sha

PRIOR=ROOT/"worker133.json.gz"
RESERVED=ROOT/"development135.json.gz"


def reserve(previous=PRIOR,path=RESERVED):
    h=overlap.load_history(previous)
    assert not h["replay_failures"]
    keys=set()
    rows=[]
    for group in ("jumptrial","jump","phasetrial","transportfit","covtrial","coverage"):
        for c in roster(group):
            key=tuple(c[k] for k in ("env","initial","noise","n","horizon"))
            if key in keys:
                continue
            keys.add(key)
            name=f"dev/{group}/{key[0]}/{key[1]}"
            r=assigned_bank(*key,name,"development")
            overlap.verify_evaluation(r,key[-1])
            rows.append(r)
    for c in roster("fittrial"):
        r=training_row(OUT,c["env"],c["ds"],"development")
        rows.append(overlap.project_training(r,[OUT/"data"]))
    a=overlap.audit(rows,h)
    h["rows"].extend([overlap._assignment(r) for r in rows])
    h["coverage"]=overlap._coverage(h)
    h["gaps"].append("later_development_recipes_and_two_fits_included")
    overlap.save(path,h)
    return dict(verified=len(keys),fits=2,additional=a,coverage=h["coverage"],prior_sha=sha(previous),
                sha=sha(path),gaps=h["gaps"],replay_failures=h["replay_failures"])


def schedule(blocks=32):
    return [dict(env=env,block=j,id=f"refit_{env}_{j:02d}",role="confirmation",
                 ds=74318107+1009*j+1123073*i,seed=341243+53*j+10007*i,
                 initial=621083019+547*j+1000973*i,noise=641083043+547*j+1000973*i)
            for j in range(blocks) for i,env in enumerate(("turb","jets"))]


def preflight(out):
    report=reserve()
    plans=schedule()
    h=overlap.load_history(RESERVED)
    links=overlap.check_seed_plan(plans,h)
    out.mkdir(exist_ok=False,parents=True)
    for name,value in (("reservations",report),("planned",dict(rows=plans,sha=digest(plans),links=links))):
        with (out/(name+".json")).open("x",encoding="utf8") as f:
            json.dump(value,f,sort_keys=True,indent=2,allow_nan=False)
            f.write("\n")
    a=report["additional"]
    print("development",a["status"],len(a["matches"]),len(a["seed_matches"]))
    print("confirmation seed plan",len(plans),len(links),links[:3])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    preflight(parser.parse_args().out)
