"""Descriptive paired H20 to H500 effects on fixed fit blocks. Primary decisions come only from risk_inference."""
import argparse
import json
from pathlib import Path
import zipfile
from contextlib import nullcontext
from collections import defaultdict

import numpy as np

if __package__:
    from . import risk_start_audit as audit, risk_block_audit as blocks, risk_tables as rt
else:
    import risk_start_audit as audit, risk_block_audit as blocks, risk_tables as rt

# Label, controller family, arm, information, window, joint, decision variables, true field trials per slot.
# The menu uses five discrete alternatives, no continuous solve. Actuator bounds match at all horizons.
SPECS=(
    ("zero","raw",None,"zero",0,False,0,0),
    ("C","raw","raw","sensor",0,False,0,0),
    ("S","state","raw","sensor",0,False,0,0),
    ("D","direct","raw","sensor",0,False,0,0),
    ("FIR","fir","raw","sensor",0,False,0,0),
    ("C_checked","checked","checked","true_step",1,False,0,2),
    ("C_menu","contrast","menu_zero_4","sensor",4,False,0,0),
    ("C_riccati","contrast","menu_riccati_4","sensor",4,False,0,0),
    ("C_learned","contrast","menu_value_4","sensor",4,False,0,0),
    ("C_pulse","contrast","pulse_zero_4","sensor",4,False,8,0),
    ("C_joint","contrast","joint_zero_4","sensor",4,True,32,0),
    ("S_joint","state","joint_zero_4","sensor",4,True,32,0),
    ("field_menu","contrast","field_zero_4","true_state",4,False,0,0),
    ("field_pulse","contrast","fieldpulse_zero_4","true_state",4,False,8,0),
    ("field_joint","contrast","fieldjoint_zero_4","true_state",4,True,32,0))
RULES={s[0]:s for s in SPECS}
MATCHES=(("C","S"),("C","D"),("C","FIR"),("C_checked","C"),
         ("C_menu","C"),("C_riccati","C_menu"),("C_learned","C_menu"),
         ("C_pulse","C_menu"),("C_joint","C_pulse"),("C_joint","C_menu"),
         ("C_joint","S_joint"),("C_joint","D"),("C_joint","FIR"),
         ("field_menu","C_menu"),("field_pulse","C_pulse"),("field_joint","C_joint"),
         ("field_joint","S_joint"),("field_joint","field_menu"),("field_pulse","field_menu"),
         ("field_joint","field_pulse"))
FIELDS=("cost","zero","gain","valid","invalid_numerator","invalid_reference","negative","adverse",
        "effort","nonzero","alarm","physical_alarm","latent_alarm","reference_alarm")
METRICS=("paid","zero","gap","gain","tail","loss_rate","adverse_rate","effort","nonzero","rms",
         "physical_rate","latent_rate","reference_rate","alarm_rate","failure_rate")
LABELS=("losses","adverse","invalid","invalid_num","invalid_zero","physical","latent","reference","alarm")
NA=float("nan")


def numeric(q):
    return np.nan if q is None else float(q)


def take(x,c,arm,n):
    """Truncate evaluations to the same assigned prefix of the 256-start bank."""
    base=x["gain"].ndim==2
    k=None if base else c["arms"].index("raw" if arm is None else arm)
    rt.require(0<n<=c["n"],"invalid start range")
    a={key:(x[key] if base else x[key][:,k])[:,:n] for key in FIELDS}
    rt.require(all(w.shape==(5,n) for w in a.values()),"shape")
    if arm is None:
        # Shared reference taken exactly once. A failed controller does not invalidate the zero path.
        cost=a["zero"]
        good=np.isfinite(cost)&(cost>0.)
        flag=np.zeros_like(good)
        ref=a["reference_alarm"]
        a=dict(cost=cost,zero=cost,gain=np.where(good,0.,NA),valid=good,invalid_reference=~good,
               invalid_numerator=~np.isfinite(cost),negative=flag,adverse=~good,effort=np.zeros_like(cost),
               nonzero=np.zeros_like(cost,int),alarm=ref,physical_alarm=ref,latent_alarm=flag,reference_alarm=ref)
    return a,k


def block(a,j):
    e=rt.evaluate(lambda key:a[key][j],rt.ENDS[j])
    for k in ("adverse","alarm","physical","latent","reference"):
        e[k+"_rate"]=e[k]/e["n"]
    e["failure_rate"]=e["invalid"]/e["n"]
    return e


def event_cost(r,x,c,k,name):
    template,_,arm,access,m,joint,vars_,calls=RULES[name]
    measured=k is not None and arm is not None
    index=measured and vars_>0
    size=c["n"]
    def count(tag):
        return int((x.get("first_"+tag,np.full((1,size),-1))[k]>0).sum()) if measured and "first_"+tag in x else NA
    z=dict(method=template,access=access,window=m,joint=joint,variables=vars_,true_trials=calls,
           extra_steps=max(calls-1,0),batch=size,measured=measured,solve_error=count("solve"),
           field_bad=count("field_bad"),bypass_bad=count("bypass_bad"),bypass_latent=count("bypass_latent"),
           max_action=x["peak_action"][k].max() if measured else NA,
           saturated=x["cap_steps"][k].sum() if measured else NA,
           residual=x["residual_mean"][k].mean() if index else NA,
           gap_bound=x["gap_mean"][k].mean() if index else NA,max_bound=x["gap_max"][k].max() if index else NA,
           source_job=r["job"])
    for label,v in (("choose","choose_ms"),("sense","observe_ms"),("advance","advance_ms")):
        times=x[v][k] if measured and label=="choose" else (x[v] if measured else np.array([NA]))
        z[label+"_mean_ms"]=times.mean()
        z[label+"_p95_ms"]=np.quantile(times,.95)
    return z


def pool(records,keys,w):
    """Shared weights over complete blocks. Empty results stay undefined."""
    n=len(records)
    rt.require(n==w.shape[1],"incomplete blocks")
    x=np.array([[numeric(v[k]) for k in keys] for v in records])
    usable=np.isfinite(x).all(0)
    result={}
    for k in keys:
        result.update({k:NA,k+"_lo":NA,k+"_hi":NA})
    if usable.any():
        z=x[:,usable]
        lo,hi=np.quantile(w@z,(.025,.975),axis=0)
        for name,value,l,h in zip(np.asarray(keys)[usable],z.mean(0),lo,hi):
            result.update({name:value,name+"_lo":l,name+"_hi":h})
    return result


def summarize(key,items,w):
    rt.require(len(items)==blocks.N and len(set(d["n"] for d in items))==1,"different assignment sizes")
    n=sum(z["n"] for z in items)
    counts={tag:sum(z[tag] for z in items) for tag in LABELS}
    worst=min(z["worst"] for z in items) if not counts["invalid"] else NA
    return dict(key,n=n,blocks=len(items),invalid_blocks=sum(int(z["invalid"]>0) for z in items),
                **counts,worst=worst,**pool(items,METRICS,w))


def paired(x,y,j):
    v,u=block(x,j),block(y,j)
    rt.require(v["n"]==u["n"],"missing mate")
    d={k:numeric(v[k])-numeric(u[k]) for k in METRICS}
    ok=x["valid"][j]&y["valid"][j]
    delta=x["gain"][j]-y["gain"][j]
    same=x["zero"][j]-y["zero"][j]
    both=(x["zero"][j]>0)&(y["zero"][j]>0)
    def n(b):
        return int(np.count_nonzero(b&ok))
    return dict(d,n=v["n"],invalid=int((~ok).sum()),higher=n(delta>0),lower=n(delta<0),tied=n(delta==0),
                loss_to_gain=n((x["gain"][j]>0)&(y["gain"][j]<0)),
                gain_to_loss=n((x["gain"][j]<0)&(y["gain"][j]>0)),
                absolute_wins=n(x["cost"][j]<y["cost"][j]),
                zero_different=int(np.count_nonzero(~np.isclose(x["zero"][j],y["zero"][j],rtol=2.e-10,atol=1.e-9))),
                max_zero_diff=np.abs(same).max() if both.all() else NA,
                mean_individual_tail=rt.lower_tenth(delta) if ok.all() else NA)


def summarize_pair(key,items,w):
    totals=("n","invalid","higher","lower","tied","loss_to_gain","gain_to_loss","absolute_wins","zero_different")
    counts={t:sum(q[t] for q in items) for t in totals}
    rt.require(counts["n"]==sum(counts[t] for t in ("invalid","higher","lower","tied")),"paired denominator")
    changes=[q["gain"] for q in items]
    return dict(key,**counts,blocks=len(items),wins=sum(int(v>0) for v in changes),
                unusable=sum(int(not np.isfinite(v)) for v in changes),
                max_zero_diff=np.max([q["max_zero_diff"] for q in items]),
                **pool(items,(*METRICS,"mean_individual_tail"),w))

def weights(env):
    # Match the original per-environment draws. They are reused across methods, conditions and costs.
    return rt.weights(blocks.N,blocks.SEEDS[env])


def build(rows,plan,folder):
    n=blocks.N
    methods=[]
    pairs=[]
    full=[]
    costs=[]
    timings=[]
    for env in rt.ENV:
        w=weights(env)
        groups=defaultdict(dict)
        for r,c in zip(rows,plan,strict=True):
            if r["env"]!=env or r["kind"] not in ("checked","raw","state","direct","fir","contrast"):
                continue
            j=r["block"]
            rt.require((r["kind"],r["condition"]) not in groups[j],"duplicate control assignment")
            groups[j][r["kind"],r["condition"]]=(c,r)
        base=defaultdict(list)
        effects=defaultdict(list)
        clock=defaultdict(list)
        for j in range(n):
            group=groups[j]
            at={}
            conditions={}
            for (kind,variant),(c,r) in group.items():
                x=audit.archive(folder,r)
                if variant=="base":
                    at[kind]=(c,r,x)
                if kind in ("raw","checked"):
                    z,_=take(x,c,kind,256)
                    conditions[kind,variant]=z
                    for u,h in enumerate(rt.ENDS):
                        agg=block(z,u)
                        full.append(dict(env=env,fit=j,kind=kind,condition=variant,h=h,**agg))
                        base["physical",kind,variant,h].append(agg)
                if variant!="base":
                    rt.require(kind in ("raw","checked"),"unexpected transfer arm")
            members={}
            for name,kind,arm,*_ in SPECS:
                c,r,x=at[kind]
                z,k=take(x,c,arm,64)
                if name!="zero":
                    clock[name].append(dict(env=env,fit=j,**event_cost(r,x,c,k,name)))
                members[name]=z
                for u,h in enumerate(rt.ENDS):
                    control=block(z,u)
                    base["comparison",name,"base",h].append(control)
                    if kind not in ("checked","raw"):
                        for origin,label in (("gain","gain"),("cost","paid"),("gap","gap"),("tail","tail")):
                            a=r["arms"][arm][str(h)][origin]
                            np.testing.assert_allclose(numeric(a),numeric(control[label]),rtol=2.e-10,
                                                       atol=1.e-9,equal_nan=True)
            for u,h in enumerate(rt.ENDS):
                for first,second in MATCHES:
                    effects["comparison",first,second,h].append(paired(members[first],members[second],u))
            # 256-start raw versus checked comparisons are kept apart from the 64-start controls.
            # No reweighting of an arm with more starts as an additional fitted model.
            for variant in (*blocks.KNOWN,*blocks.NOVEL):
                current={}
                for kind in ("checked","raw"):
                    current[kind]=conditions[kind,variant]
                    if variant!="base":
                        reference=conditions[kind,"base"]
                        for u,h in enumerate(rt.ENDS):
                            effects[kind,variant,"base",h].append(paired(current[kind],reference,u))
                for u,h in enumerate(rt.ENDS):
                    effects["screen",variant,"raw",h].append(paired(current["checked"],current["raw"],u))
        for (panel,name,target,h),items in base.items():
            key=dict(env=env,panel=panel,method=name,condition=target,h=h)
            methods.append(summarize(key,items,w))
        for (group,left,right,h),items in effects.items():
            key=dict(env=env,panel=group,left=left,right=right,h=h)
            pairs.append(summarize_pair(key,items,w))
        for label,records in clock.items():
            rt.require(len(records)==n,"missing latency sample")
            timings.extend(records)
            first=records[0]
            traits=("env","method","access","window","joint","variables","true_trials","extra_steps","batch","measured")
            common={q:first[q] for q in traits}
            rt.require(all(all(d[k]==v for k,v in common.items()) for d in records),"method identity")
            avg=("choose_mean_ms","choose_p95_ms","sense_mean_ms","advance_mean_ms","gap_bound","residual")
            stats=pool(records,avg,w)
            for k in ("max_action","max_bound"):
                stats[k]=np.max([r[k] for r in records])
            for k in ("solve_error","field_bad","bypass_bad","bypass_latent","saturated"):
                stats[k]=sum(r[k] for r in records)
            costs.append(dict(common,**stats))
    return dict(methods=methods,pairs=pairs,physics_blocks=full,timing_blocks=timings,costs=costs)


def run(root,source,out):
    records,_=blocks.load(root)
    plan=json.loads((root/"registration"/"examine.json").read_bytes())["jobs"]
    manager=nullcontext(source) if source.is_dir() else zipfile.ZipFile(source)
    with manager as folder:
        tables=build(records,plan,folder)
    for name,rows in tables.items():
        rt.write_table(out/(name+".csv"),rows)
        print(name,len(rows))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("starts",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    run(args.root,args.starts,args.out)
