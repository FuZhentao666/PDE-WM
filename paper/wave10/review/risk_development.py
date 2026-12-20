"""Recompute the planning, gate, reference and true-simulator development tables."""
import argparse
from pathlib import Path
import numpy as np

if __package__:
    from . import risk_tables as rt
else:
    import risk_tables as rt

SUITES=("planning","fieldpulse","gates","history","references","oracle")
COUNT=dict(planning=37,fieldpulse=1,gates=31,history=8,references=2,oracle=9)
H=500


def labels(name,arm):
    if name=="oracle":
        return "field" if arm in ("feedback","zero") else "field_with_preview"
    if arm.startswith("field"):
        return "projection" if arm.startswith("field_") else "projection_continuous"
    if arm.startswith("true_"):
        return "one_step_simulator"
    return "sensors"


def timing(jobs,x,s,idx,k,name):
    """Choice stage is a timed batch. Observer and advance stages are shared."""
    none=dict(batch_mean_ms=None,batch_p50_ms=None,batch_p95_ms=None,batch_max_ms=None,
              shared_observe_ms=None,shared_step_ms=None,shared_extra_ms=None,acceptance=None,
              cap_rate=None,residual=None,gap_bound=None,failed_solve=None,extra_steps=None,
              adjoints=None,gradient_periods=None,suite_seconds=None)
    arm=jobs[0]["arms"][k]
    none["cap_rate"]=x[s+"cap_steps"][idx,k].mean()/H
    if name=="oracle":
        j,=jobs
        b=j["budget"][arm]
        none.update(suite_seconds=j["elapsed"],extra_steps=b["extra_periods"],adjoints=b["adjoints"],
                    gradient_periods=b["gradient_periods"])
        return none
    choose=x[s+"choose_ms"][idx,k]
    rt.require((choose>=0).all() and np.isfinite(choose).all() and choose.shape==(len(jobs),H),
               "invalid latency")
    codes=x[s+"stored_codes"][idx,k]
    accepted=x[s+"accepted"][idx,k]
    rt.require(((accepted>=0)&(accepted<=codes)&(codes<=H)).all(),"unknown codes")
    measure=5*jobs[0]["config"]["n"]*H if arm in jobs[0].get("extra_true",[]) else 0
    none.update(extra_steps=measure,adjoints=0,gradient_periods=0,
                batch_mean_ms=choose.mean(),batch_p50_ms=np.median(choose),
                batch_p95_ms=np.quantile(choose,.95),batch_max_ms=choose.max(),
                shared_observe_ms=x[s+"observe_ms"][idx].mean(),
                shared_step_ms=x[s+"advance_ms"][idx].mean(),
                shared_extra_ms=x[s+"privileged_simulations_ms"][idx].mean(),
                acceptance=accepted.mean()/H if (codes==H).all() else None,
                residual=x[s+"residual_mean"][idx,k].mean(),gap_bound=x[s+"gap_mean"][idx,k].mean(),
                failed_solve=int((x[s+"first_solve"][idx,k]>0).sum()),
                suite_seconds=np.mean([j["loop_seconds"] for j in jobs]))
    return none


def group_rows(name,m,x,e,group,anchors,bank):
    s=group+"_"
    jobs=sorted([j for j in m["jobs"] if j["config"]["env"]==e and j["suite"]==group],
                key=lambda j:j["config"]["fit"])
    is_oracle=name=="oracle"
    n=8 if is_oracle else 64
    blocks=1 if is_oracle else 3
    rt.require([j["config"]["fit"] for j in jobs]==list(range(blocks)),"missing observer")
    arms=jobs[0]["arms"]
    rt.require(len(arms)==len(set(arms)) and all(j["arms"]==arms for j in jobs),"arm order")
    rt.require(len({j["inputs"] for j in jobs})==blocks,"shared development input")
    idx=[j["row"] for j in jobs]
    for b,j in enumerate(jobs):
        c=j["config"]
        rt.require((c["horizon"],c["n"],c["variant"])==(H,n,"base"),"clock or condition")
        token=(e,b,is_oracle)
        proof={k:j[k] for k in ("hashes","weights","inputs","solver","fit")}
        z=x[s+"zero"][j["row"]]
        if token not in anchors:
            anchors[token]=(proof,z[:,0].copy())
        p,base=anchors[token]
        rt.require(proof==p,"different physical or observer inputs")
        np.testing.assert_allclose(z,np.broadcast_to(base[:,None],z.shape),atol=1.e-8,rtol=2.e-10)
    rows=[]
    for k,arm in enumerate(arms):
        header=dict(env=e,panel=name,proposal=group,arm=arm,access=labels(name,arm))
        stats=timing(jobs,x,s,idx,k,name)
        rt.require(x[s+"gain"][idx,-1,k].shape==(blocks,n),"wrong panel axes")
        a=x[s+"gain"][idx,-1,k]
        b=x[s+"cost"][idx,-1,k]
        ref=x[s+"zero"][idx,-1,k]
        ok=x[s+"valid"][idx,-1,k]
        bank[e,name,group,arm]=dict(gain=a,cost=b,zero=ref,valid=ok,header=header,stats=stats)
        for t,h in enumerate(rt.ENDS):
            row=rt.evaluate(lambda key:x[s+key][idx,t,k],h)
            rt.require(row["n"]==n*blocks,"missing endpoint")
            rows.append(dict(header,h=h,blocks=blocks,**row))
        # Verify original action accounting even when trajectory costs fail.
        np.testing.assert_allclose(x[s+"effort"][idx,-1,k]*.01,x[s+"fee"][idx,k],atol=1.e-9)
    return rows


def collect(root):
    anchors={}
    bank={}
    totals=[]
    for name in SUITES:
        m,x=rt.panel(root,name)
        groups=sorted({j["suite"] for j in m["jobs"]})
        for g in groups:
            rows=sorted(j["row"] for j in m["jobs"] if j["suite"]==g)
            rt.require(rows==list(range(len(rows))) and x[g+"_gain"].shape[0]==len(rows),"row identities")
        for e in rt.ENV:
            begin=len(totals)
            for g in groups:
                totals.extend(group_rows(name,m,x,e,g,anchors,bank))
            rt.require(len(totals)-begin==COUNT[name]*len(rt.ENDS),"incomplete arm count")
    return totals,bank


def contrasts():
    def c(arm):
        return ("planning","contrast",arm)
    for h in (1,2,4,8,16):
        for value in ("riccati","value"):
            yield c(f"menu_{value}_{h}"),c(f"menu_zero_{h}")
        if h>1:
            yield c(f"joint_zero_{h}"),c(f"pulse_zero_{h}")
    yield c("joint_riccati_4"),c("pulse_riccati_4")
    for h in (1,4,16):
        for value in ("zero","riccati","value"):
            yield c(f"field_{value}_{h}"),c(f"menu_{value}_{h}")
    for other in (c("joint_zero_4"),c("field_zero_4"),("fieldpulse","contrast","fieldpulse_zero_4")):
        yield c("fieldjoint_zero_4"),other
    for a in ("linear_mpc","state_mpc","contrast_mpc","kf_history_mpc","dmdc_kf_lqr"):
        yield c("raw"),("history","history",a)
    for g in ("contrast","direct"):
        for name in ("quarter","half","threequarter","bare","short","constant","temporal",
                     "temporal_gate","penalty","matched","threshold","random","true_gate","true_short","raw"):
            yield ("gates",g,"gate"),c("raw") if g=="contrast" and name=="raw" else ("gates",g,name)
    yield ("oracle","opt","joint2"),("oracle","opt","pulse2")
    yield ("oracle","menu","menu2_feedback"),("oracle","menu","menu2_zero")
    yield ("oracle","menu","menu2_zero"),("oracle","menu","menu1")


def pair_rows(bank):
    for i,e in enumerate(rt.ENV):
        w=rt.weights(3,7701711+i)
        for a,b in contrasts():
            first,second=[bank[(e,*key)] for key in (a,b)]
            x,y=first["gain"],second["gain"]
            ok=first["valid"]&second["valid"]
            rt.require(x.shape==y.shape==ok.shape,"paired dimensions")
            n=x.shape[0]
            gains=np.full(x.shape,np.nan)
            gains[ok]=x[ok]-y[ok]
            diffs=np.full(x.shape,np.nan)
            diffs[ok]=first["cost"][ok]-second["cost"][ok]
            def describe(v):
                z=v.mean(1)
                return rt.interval(z,w) if n==3 else (z[0],None,None)
            avg,lo,hi=describe(gains)
            paid,low,high=describe(diffs)
            both=ok.sum()
            win=(ok&(x>y)).sum()
            tied=(ok&(x==y)).sum()
            yield dict(env=e,first="/".join(a),second="/".join(b),blocks=n,n=x.size,
                       unusable=x.size-both,wins=win,ties=tied,losses=both-win-tied,
                       gain_diff=avg,gain_lo=lo,gain_hi=hi,cost_diff=paid,cost_lo=low,cost_hi=high,
                       **{"block_"+str(k):gains[k].mean() if k<n else None for k in range(3)})


def latency_limits(totals,bank):
    """Post hoc empirical envelopes. No interpolation or substitution for the tested controls."""
    limits=(.25,.5,1.,1.5,2.5,3.5,5.,6.)
    for e in rt.ENV:
        for kind in ("sensors","projection"):
            pool=[r for r in totals if r["env"]==e and r["h"]==H and
                  r["access"].startswith(kind) and (r["panel"] in ("planning","fieldpulse","history","references")
                  or (r["panel"]=="gates" and r["arm"]=="raw" and r["proposal"]=="direct"))]
            for limit in limits:
                def time(row):
                    return bank[e,row["panel"],row["proposal"],row["arm"]]["stats"]["batch_p95_ms"]
                candidates=[r for r in pool if time(r)<=limit]
                finite=[r for r in candidates if not r["invalid"]]
                winner=max(finite,key=lambda r:(r["gain"],r["tail"],-time(r)),default=None)
                safest=max(finite,key=lambda r:(r["tail"],r["gain"],-time(r)),default=None)
                def payload(prefix,r):
                    q={k:None if r is None else r[k] for k in ("panel","proposal","arm","gain","tail","losses")}
                    q["p95_ms"]=None if r is None else time(r)
                    return {prefix+"_"+k:v for k,v in q.items()}
                yield dict(env=e,information=kind,choice_p95_limit_ms=limit,pool=len(pool),
                           candidates=len(candidates),incomplete=len(candidates)-len(finite),
                           failed_assignments=sum(r["invalid"] for r in candidates),
                           **payload("mean",winner),**payload("tail",safest))


def run(root,out):
    all_rows,bank=collect(root)
    rt.write_table(out/"methods.csv",all_rows)
    times=[dict(q["header"],**q["stats"]) for q in bank.values()]
    rt.write_table(out/"costs.csv",times)
    pairs=list(pair_rows(bank))
    rt.write_table(out/"paired.csv",pairs)
    rt.write_table(out/"latency.csv",latency_limits(all_rows,bank))
    print("Validated",len(all_rows),"endpoint rows,",len(times),"timing rows and",len(pairs),"paired comparisons")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    run(args.root,args.out)
