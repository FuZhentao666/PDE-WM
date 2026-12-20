"""Compare archived Jets commands, fixed-input replays and new feedback on matched grids."""
import argparse
from pathlib import Path
import numpy as np

if __package__:
    from . import risk_tables as rt
else:
    import risk_tables as rt

GRIDS=("g128s40","g128s20","g64s40","g64s20")
ARMS=("joint_riccati_4","pulse_riccati_4","joint_zero_4")


def pair_valid(old,new,a,b):
    rt.require(old.dtype==new.dtype==bool and old.shape==new.shape==a.shape==b.shape,"paired shapes")
    both=old & new
    flip=both&(((a<0)&(b>0))|((b<0)&(a>0)))
    return dict(recovered=~old&new,newly_invalid=old&~new,both_invalid=~old&~new,
                both_valid=both,sign_flip=flip)


def verify_archive(root,m,x):
    plan,base=rt.panel(root,"planning")
    rt.require(tuple(m["schemes"])==GRIDS and tuple(m["arms"])==ARMS and m["fits"]==[0,1,2],
               "method or grid change")
    ref=sorted([j for j in plan["jobs"] if j["config"]["env"]=="jets"],key=lambda j:j["config"]["fit"])
    rt.require(len(ref)==3 and len(m["jobs"])==12,"receipt count")
    for r,j in enumerate(m["jobs"]):
        c=j["config"]
        source=ref[r%3]
        rt.require((c["scheme"],c["fit"])==(GRIDS[r//3],r%3) and j["inputs"]==source["inputs"]
                   and j["weights"]==source["weights"] and j["archive"]["job"]==source["job"]
                   and c["source_records"]==source["attempts"][-1]["records"]
                   and c["source_summary"]==source["attempts"][-1]["summary"],"wrong command source")
    for key,v in x.items():
        if not key.startswith("original_"):
            continue
        short=key[len("original_"):]
        if short=="first_observation":
            short="first_invalid_observation"
        elif short=="first_paid":
            short="first_invalid_cost"
        a=base["contrast_"+short][[j["row"] for j in ref]]
        old=a[...,[ref[0]["arms"].index(k) for k in ARMS],:]
        np.testing.assert_array_equal(v,np.broadcast_to(old,v.shape))
    rt.require(np.all(x["replay_steps"]>=x["strict_steps"]) and np.all(x["replay_steps"]<=500),
               "clock beyond first unusable command")
    bad=x["original_first_paid"]
    rt.require(np.array_equal(np.where(bad>0,bad,500),x["replay_steps"]),"replay horizon")
    rt.require(np.array_equal(bad>0,x["replay_at_paid_present"]),"missing terminal replay")
    return sum(j["rk4_steps"] for j in m["jobs"])


def chronology(x,grid,i,k):
    def event(key):
        return x[key][i,:,k].ravel()
    old=event("original_first_paid")
    replay=event("first_replay_invalid")
    paid=event("first_paid")
    n=len(old)
    row=dict(scheme=grid,arm=ARMS[k],n=n,first_command_max=event("initial_action_error").max(),
             replay_steps=event("replay_steps").sum(),strict_steps=event("strict_steps").sum(),
             old_paid=(old>0).sum(),replay_paid=(replay>0).sum(),closed_paid=(paid>0).sum(),
             replay_old_paid=((old>0)&(replay>0)).sum(),replay_new_paid=((old<0)&(replay>0)).sum(),
             closed_old_paid=((old>0)&(paid>0)).sum(),closed_new_paid=((old<0)&(paid>0)).sum(),
             replay_at_old_failure_alarm=event("replay_at_paid_alarm").sum(),
             replay_at_old_failure_invalid=event("replay_at_paid_invalid").sum(),
             replay_before_alarm_invalid=(event("first_strict_invalid")>0).sum(),
             replay_physical=(event("first_replay_physical")>0).sum())
    for name,prefix in (("old","original_"),("closed","")):
        f=event(prefix+"first_paid")
        phys=event(prefix+"first_physical")
        obs=event(prefix+"first_observation")
        solve=event(prefix+"first_solve")
        row[name+"_alarm_first"]=((f>0)&(phys>0)&(phys<f)).sum()
        row[name+"_both_next"]=((f>0)&(obs==f+1)&(solve==f+1)).sum()
        row[name+"_same_observation"]=((f>0)&(obs==f)).sum()
        row[name+"_solve_later"]=((f>0)&(solve>f+1)).sum()
        lag=(f-phys)[(f>0)&(phys>0)]
        row[name+"_lag_min"]=lag.min() if lag.size else None
        row[name+"_lag_median"]=np.median(lag) if lag.size else None
        row[name+"_lag_max"]=lag.max() if lag.size else None
    for scope in ("paid","physical"):
        key="replay_at_"+scope+"_"
        present=event(key+"present")
        for field in ("energy","high","transport"):
            vals=event(key+field)[present]
            row[scope+"_"+field+"_missing"]=(~np.isfinite(vals)).sum()
            row[scope+"_"+field+"_median"]=np.median(vals) if len(vals) and np.isfinite(vals).all() else None
    return row


def run(root,out):
    m,x=rt.panel(root,"riccheck")
    rk4=verify_archive(root,m,x)
    clocks=[]
    curves=[]
    for i,grid in enumerate(GRIDS):
        for k,arm in enumerate(ARMS):
            clocks.append(chronology(x,grid,i,k))
            for t,h in enumerate(rt.ENDS):
                def point(key):
                    return x[key][i,:,t,k]
                orig=rt.evaluate(lambda key:point("original_"+key),h)
                new=rt.evaluate(point,h)
                change=pair_valid(*map(point,("original_valid","valid","original_gain","gain")))
                for key,value in change.items():
                    np.testing.assert_array_equal(point(key),value)
                curves.append(dict(scheme=grid,arm=arm,h=h,original_gain=orig["gain"],
                                   original_invalid=orig["invalid"],original_losses=orig["losses"],
                                   original_physical=orig["physical"],**new,
                                   **{k:int(v.sum()) for k,v in change.items()}))
    rt.write_table(out/"grids.csv",curves)
    rt.write_table(out/"replay.csv",clocks)
    print("Validated",rk4,"solver substeps,",len(curves),"paired endpoints and",len(clocks),"chronologies")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    a=cli.parse_args()
    run(a.root,a.out)
