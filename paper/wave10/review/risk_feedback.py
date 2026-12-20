"""Recompute full-trajectory prediction coverage and offline vs feedback pairs from compact receipts."""
import argparse
from pathlib import Path

import numpy as np
if __package__:
    from . import risk_tables as rt
else:
    import risk_tables as rt

H=500
ARMS=("raw","bare","gate")
DATES=np.array([1,20,50,100,150,200,250,300,350,400,450,490,500])
CHECKS={"single":np.array([19]),"dates":DATES-1,"full":np.arange(H)}
SCENARIOS=(("turb","base"),("jets","base"),("turb","hold"))


def take(a,idx):
    rt.require(a.shape==idx.shape+(5,) and ((idx>=0)&(idx<5)).all(),"invalid menu index")
    return np.take_along_axis(a,idx[...,None],axis=-1)[...,0]


def close(a,b):
    np.testing.assert_allclose(a,b,atol=2.e-8,rtol=2.e-10,equal_nan=True)


def simultaneous(d,u):
    rt.require(d.shape==u.shape and d.ndim==2 and d.shape[-1]==5,"bad menu")
    ok=np.isfinite(d)&np.isfinite(u)&(d<=u)
    rows=ok.all(-1)
    return dict(pointwise=ok.mean(),nonzero_slots=ok[:,1:].mean(),menu_rate=rows.mean(),
                simultaneous=rows.all(),full_action=ok[:,-1].all())


def selected(y,bound):
    """Only the positive part of each shortfall can relax the applied inequality."""
    rt.require(y.ndim==1 and bound.shape==y.shape,"bad selection")
    v=np.maximum(0.,y-bound).sum()
    return dict(sum_D=y.sum(),sum_upper=bound.sum(),sum_violation=v,
                violations=int((y>bound).sum()),limit=bound.sum()+v)


def validate(get):
    d,s,t,upper,pred=[get("branch_"+k).squeeze(2) for k in ("D","S","T","upper","pred")]
    code,bare,gate=[get("branch_"+k).squeeze(2) for k in ("code","bare_code","gate_code")]
    rt.require(d.shape==(H,3,5) and s.shape==t.shape==d.shape,"branch history")
    good=np.isfinite(d)&np.isfinite(t)&np.isfinite(s)
    close(d[good],(t-s)[good])
    close(t[-1][good[-1]],0.)
    for v in (d,s,t,pred,upper):
        close(v[...,0],0.)
    complete=get("stats_complete")[:,0]
    rt.require(complete.shape==(3,),"all histories")
    # A compressed packet retains counts for invalid rows. Never infer their unrecorded locations.
    for j,arm in enumerate(ARMS):
        if not complete[j]:
            continue
        rt.require(np.isfinite(d[:,j]).all() and np.isfinite(upper[:,j]).all() and
                   np.isfinite(pred[:,j]).all(),"invalid complete label")
        np.testing.assert_array_equal(bare[:,j],pred[:,j].argmin(-1))
        np.testing.assert_array_equal(gate[:,j],upper[:,j].argmin(-1))
        actual=(np.full(H,4) if j==0 else (bare if j==1 else gate)[:,j])
        np.testing.assert_array_equal(code[:,j],actual)
        applied=take(d[:,j],actual)
        score=take((pred if j==1 else upper)[:,j],actual)
        if j:
            rt.require((score<=0.).all(),"selected upper estimate over threshold")
        q=selected(applied,score)
        for k,v in q.items():
            close(v,get("stats_"+k)[j,0])
        cost=get("cost")[-1,j,0]
        ref=get("zero")[-1,j,0]
        close(cost-ref,q["sum_D"])
        rt.require(cost-ref<=q["limit"]+2.e-8+2.e-10*abs(cost-ref),"cumulative shortfall")
        if j:
            rt.require(q["sum_D"]<=q["sum_violation"]+2.e-8,"positive compensated excess")
        for name,times in CHECKS.items():
            totals=simultaneous(d[times,j],upper[times,j])
            for k,v in totals.items():
                close(v,get(name+"_"+k)[j,0])
            calibrated=take(upper[times,j],code[times,j])
            close((applied[times]<=calibrated).all(),get(name+"_selected")[j,0])
            close((applied[times]<=score[times]).all(),get(name+"_applied")[j,0])
        if j and complete[0]:
            ix=(bare if j==1 else gate)[:,0]
            amount=take(d[:,0],ix)
            limit=take((pred if j==1 else upper)[:,0],ix)
            r=selected(amount,limit)
            for k,v in dict(offline_D=r["sum_D"],offline_gain_proxy=-100*r["sum_D"]/ref,
                            offline_violation=r["sum_violation"],offline_accepted=(ix>0).sum(),
                            closed_D=cost-ref,closed_gain=100*(ref-cost)/ref,
                            closed_violation=q["sum_violation"],closed_accepted=(actual>0).sum()).items():
                close(v,get("pairs_"+k)[j-1,0])
    return complete


def calculate(root):
    m,x=rt.panel(root,"coverage")
    rt.require(len(m["jobs"])==18,"unassigned cases")
    outcomes,all_pairs=[],[]
    seen=set()
    match={}
    for job in m["jobs"]:
        c=job["config"]
        env,var,fit,prop=c["env"],c["variant"],c["fit"],c["proposal"]
        idx=job["row"]
        key=env,var,fit,prop
        rt.require(key not in seen and (env,var) in SCENARIOS and fit in range(3) and prop in ("direct","contrast")
                   and c["horizon"]==H and c["n"]==1 and job["suite"]==prop and
                   tuple(c["arms"])==ARMS and job["period_steps"]==1503500,"changed trial")
        seen.add(key)
        def get(k):
            return x[prop+"_"+k][idx]
        signature=(job["inputs"],job["weights"],c["initial"],c["noise"])
        rt.require(match.setdefault((env,fit),signature)==signature,"unpaired nuisance or weights")
        complete=validate(get)
        base=dict(env=env,variant=var,fit=fit,proposal=prop,input_id=job["inputs"],job=job["job"])
        for j,arm in enumerate(ARMS):
            row=rt.evaluate(lambda k:get(k)[-1,j],H)
            cols=dict(base,policy=arm,margin=float(get("branch_margin")),**row)
            for k in ("complete","tree_valid","sum_D","sum_upper","sum_violation","violations","misses",
                      "limit","slack","identity_error","accepted","inactive","unsafe","all_rejected"):
                cols[k]=get("stats_"+k)[j,0]
            for scope in CHECKS:
                for item in ("nonzero_slots","simultaneous","pointwise","full_action","menu_rate","applied",
                             "offline_gate","first_miss","selected","invalid","worst_score"):
                    name=scope+"_"+item
                    cols[name]=get(name)[j,0]
            outcomes.append(cols)
            if j:
                pair=dict(base,policy=arm)
                for k in ("valid","offline_D","offline_gain_proxy","offline_violation","offline_accepted",
                          "closed_accepted","closed_D","closed_gain","closed_violation","raw_gain","sign_change"):
                    pair[k]=get("pairs_"+k)[j-1,0]
                rt.require(not pair["valid"] or complete[j],"changed validity")
                all_pairs.append(pair)
    return outcomes,all_pairs


def summary(rows):
    for env,var in SCENARIOS:
        for name in ARMS:
            cases=[r for r in rows if (r["env"],r["variant"],r["policy"])==(env,var,name)]
            rt.require(len(cases)==6,"missing method")
            q=dict(env=env,variant=var,history=name,paths=len(cases))
            for k in ("invalid","inactive","accepted","unsafe","violations","misses","complete"):
                q[k]=sum(r[k] for r in cases)
            for clock in CHECKS:
                for k in ("nonzero_slots","pointwise","menu_rate","simultaneous","applied","selected"):
                    key=clock+"_"+k
                    values=[r[key] for r in cases]
                    q[key]=sum(values) if k in ("simultaneous","applied","selected") else np.mean(values)
            yield q


def run(root,out):
    rows,pairs=calculate(root)
    rt.write_table(out/"coverage.csv",rows)
    rt.write_table(out/"screen.csv",pairs)
    rt.write_table(out/"coverage_counts.csv",summary(rows))
    print("checked",len(rows),"paths and",len(pairs),"same-start comparisons")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    run(args.root,args.out)
