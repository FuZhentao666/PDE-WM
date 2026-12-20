"""Build an input-only census including the pre-release registration of the first family."""
import argparse
from pathlib import Path
from scripts import register_wave10_risk as prior, check_wave10_risk_overlap as audit
from pde_wm.wave10_risk_io import ROOT,digest,read
from pde_wm.wave10.common import sha
from pde_wm import wave10_risk_refit as refit
from pde_wm import wave10_risk_futures as future

GROUP=ROOT/"g30"
HOME=ROOT/"data30"
REG=GROUP/"registration"
RESERVATION=REG/"reservation.json"
HISTORY=REG/"history.json.gz"
V10="ea4dab1bc6a1b64ef91d156cf9f075962b91eb4115d3f0b20fb5c04fccfdde18"
TASKS=("turb","jets")
N,H=256,500


def schedule():
    return [dict(env=env,block=j,id=f"exchange_{env}_{j:02d}",role="exchange_holdout",
                 ds=94728011+1319*j+1119839*i,seed=481879+37*j+10987*i,
                 initial=731485017+743*j+1126897*i,noise=751485137+743*j+1126897*i)
            for j in range(32) for i,env in enumerate(TASKS)]


def frozen_history():
    """Do not inspect or reference previous evaluation jobs or any released outcome."""
    assert sha(prior.INPUT)==V10
    old=read(prior.INPUT)
    h=prior.audit_history()
    assert old["pass"] and old["history"]==digest(h)
    assigned=prior.schedule()
    root=prior.design.TRAINING
    rows=[]
    for r in assigned:
        v=refit.training_row(root,r["env"],r["ds"],"confirmation_train")
        claim=old["claims"][r["id"]]
        assert digest([m["stream_id"] for m in v["teaching"]])==claim["stream"]
        rows.append(audit.project_training(v,[root/"data"]))
    for r in assigned:
        b=refit.assigned_bank(r["env"],r["initial"],r["noise"],N,H,r["id"],"confirmation")
        assert b["proof"]==old["claims"][r["id"]]["proof"]
        rows.append(b)
        print("reconciled previous inputs",r["id"],flush=True)
    assert digest(rows)==old["report"]["assignment_digest"]
    h["rows"].extend(audit._assignment(v) for v in rows)
    for name in ("probe","suffix"):
        for c in future.roster(name):
            k=c["future_seed"]
            h["ranges"].append([f'future14/{name}/{c["env"]}/{c["fit"]}/{c["origin"]}',k,k])
    h["coverage"]=audit._coverage(h)
    return h


def check(h):
    rows=schedule()
    links=audit.check_seed_plan(rows,h)
    print("proposed refits",len(rows),"linked seeds",len(links),links[:3],flush=True)
    assert len(rows)==len({q["id"] for q in rows})==64 and not links
    return dict(v10=V10,history=digest(h),rows=rows,links=links,prior=h["coverage"])


def reserve():
    revision=prior.revision()
    assert not (GROUP/"supply").exists() and not HOME.exists() and not RESERVATION.exists()
    h=frozen_history() if not HISTORY.exists() else audit.load_history(HISTORY)
    stamp=check(h)
    if not HISTORY.exists():
        audit.save(HISTORY,h)
    assert digest(audit.load_history(HISTORY))==stamp["history"]
    data=dict(stamp,saved=prior.now(),revision=revision,procedure=sha(Path(__file__)),
              protocol=sha(prior.SOURCE/"docs/WAVE10_RISK_EXCHANGE.md"),archive=sha(HISTORY))
    prior.create(RESERVATION,data)
    print("reserved",sha(RESERVATION),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds-only",action="store_true")
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    if args.seeds_only:
        h=prior.audit_history()
        assert not audit.check_seed_plan(schedule()+prior.schedule(),h)
        print("proposed seed ranges disjoint")
    else:
        reserve()
