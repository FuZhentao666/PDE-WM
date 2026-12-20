"""Audit all original and projected physical starts and the complete future streams before use."""
from pde_wm import wave10_exchange_supply as supply
from pde_wm.wave10_risk_io import digest,read

plan=supply.plan
cm=supply.cm
audit=plan.audit
SUPPLY="8667dfea5ae44c6c0f30f7c60c5475c3f4efe9fe"
GATE=plan.REG/"physical.json"


def population(data,teachers=None):
    rows=[]
    labels={}
    for q in plan.schedule():
        name=q["id"]
        env,ds=q["env"],q["ds"]
        path=cm.base(env,ds)
        ready=read(path/"ready.json")
        m=data[name]["input"]
        assert cm.sha(path/"ready.json")==m["ready"] and ready["anchor"]["anchor_id"]==m["anchor"]
        t=dict(id="fit_"+name,env=env,role=supply.LABEL,ds=ds,seed=q["seed"],fingerprint=ready["fingerprint"])
        if teachers is not None:
            t.update(teaching=teachers[name])
        rows.append(audit.project_training(t,[plan.HOME/"data"]))
        v=plan.refit.assigned_bank(env,q["initial"],q["noise"],plan.N,plan.H,name,q["role"])
        verification=audit.verify_evaluation(v,plan.H)
        labels[name]=dict(proof=v["proof"],replay=verification,assignment=digest(v))
        rows.append(v)
        print("verified inputs",name,flush=True)
    return rows,labels


def authorize():
    rev=plan.prior.revision()
    old=supply.sealed()
    assert not GATE.exists() and not (plan.GROUP/"refits").exists()
    assert cm.sha(plan.HISTORY)==old["archive"]
    h=audit.load_history(plan.HISTORY)
    assert digest(h)==old["history"]
    data=supply.deposited(SUPPLY)
    rows,claims=population(data)
    result=audit.audit(rows,h)
    wait={"fit_"+q["id"]:["teaching"] for q in plan.schedule()}
    ok=result["status"]=="no_match_in_checked_inputs" and result["assignment_gaps"]==wait
    msg=dict(registration=supply.LOCK,checked=plan.prior.now(),source=rev,
             supply=data,claims=claims,audit=result,allowed=ok)
    plan.prior.create(GATE,msg)
    print("physical",result["counts"],flush=True)
    print("authorize",ok,cm.sha(GATE),flush=True)
    assert ok,"unexpected collision or input gap"


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    authorize()
