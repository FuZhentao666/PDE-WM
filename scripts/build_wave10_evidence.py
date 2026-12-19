"""Bind the historical, diagnostic and first external comparisons to manuscript rows.

The five historical settings use original weights and a different machine.
The CPU rerun preserves the recipe. Its outcomes are never paired to Wave 9.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
ENVS={"ks":"ks1d_burnin","jets":"ns2d_jets_switch","turb":"ns2d_turb_switch"}
METHODS={"ph":"res_ph_cayley","gru":"res_gru_rssm","linear":"res_linear_exact"}
EXTERNAL=("cg_burgers","cg_ac","cg_ks")
QUERIES=(("half.direct","half.adaptive_linear"),("half.contrast","half.state"),("half.direct","zero"))
TASKS=(("ks","stationary","KS"),("jets","multi_jump","Jets · jumps"),("jets","drift","Jets · drift"),
       ("turb","multi_jump","Turb · jumps"),("turb","drift","Turb · drift"))
HEADS=("linear","free","ph","gru")


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def single(records,**fields):
    q=[r for r in records if all(r[k]==v for k,v in fields.items())]
    require(len(q)==1,f"Missing or repeated observation for {fields}")
    return q[0]


def interval(label,record,*,point_only=False):
    x,ci=record["estimate"],record["ci95"]
    require((x is None and ci is None) or (point_only and ci is None and math.isfinite(x)) or (x is not None and ci is not None and len(ci)==2 and
            all(math.isfinite(i) for i in (x,*ci)) and ci[0]<=ci[1]),f"Invalid interval for {label}")
    return {label:x,label+"_lo":ci[0] if ci else None,label+"_hi":ci[1] if ci else None}


def archive_comparison(w9,rerun):
    v=rerun["validation"]
    require(v["finite_match"]+v["nan_pair"]+v["inf_to_null"]==3360 and v["identity_replays"]==15,
            "Incomplete instrument comparison")
    require(len(w9["groups"])==1342 and w9["B"]==20000 and len(w9["e13_duplicates"])==7,
            "Historical audit changed")
    result=[]
    for env,schedule,title in TASKS:
        for method,name in METHODS.items():
            old=single(w9["groups"],study="E4",env=ENVS[env],setting=schedule+"/H500",
                       condition="t500",method=name)
            group=rerun["groups"][title][method]
            cur=group["scores"]["500"]
            for tag,r in (("archive",old),("cpu",cur)):
                n=32 if method=="linear" else 96
                require(r["n"]==n and r["design"]["B"]==20000 and
                        r["design"]["trajectories_per_dataset"]==32 and r["design"]["training"]==n//32,
                        "Reused training or test label")
                require((r["mean_gain_pct"]["estimate"] is None)==(r["n_nonfinite"]!=0),
                        "Mean unavailable or conditioned on survivors")
                data=dict(env=env,schedule=schedule,model=method,source=tag,n=n,invalid=r["n_nonfinite"])
                for label,k in (("gain","mean_gain_pct"),("cost","mean_cost"),("untreated","mean_zero_cost"),
                                ("adverse","negative_or_nonfinite_rate"),("worst10","worst10_pct"),
                                ("cvar10","cvar10_pct"),("phys","physical_failure_rate"),
                                ("latent","latent_failure_rate")):
                    data.update(interval(label,r[k],point_only=tag=="archive" and label in ("phys","latent")))
                # Historical per-module times are not inferred from an invalid final score.
                cpu=tag=="cpu"
                data.update(invalid_denominators=r.get("invalid_zero_denominators") if cpu else None,
                            invalid_control=r.get("nonfinite_control_cost") if cpu else None,
                            first_events=sum(group["modules"].values()) if cpu else None,
                            first_median=(group["q10_50_90"] or [None]*3)[1] if cpu else None)
                if cpu:
                    require(data["first_events"]==r["first_numerical_events"],"Event count differs")
                result.append(data)
    return result


def old_filter(w9):
    out=[]
    for env,e in ENVS.items():
        for method in ("res_ph_cayley","res_ph_fixed_gain"):
            q=[r for r in w9["e9_field"] if r["env"]==e and r["method"]==method]
            require(sorted(r["seed"] for r in q)==[42,43,44],"Missing reconstruction seed")
            g=[single(w9["groups"],env=e,study="E9",setting="separate_training",method=method,condition=k)
               for k in ("ID","OOD")]
            out.append(dict(env=env,model=method,relative_l2=mean(r["clean_post_rel_l2"] for r in q),
                            **interval("id_gain",g[0]["mean_gain_pct"]),
                            **interval("ood_gain",g[1]["mean_gain_pct"]),
                            **interval("id_negative",g[0]["negative_rate"])))
    return out


def matched_filters(arms,pairs):
    result=[]
    for env in ENVS:
        for model in HEADS:
            for h in ("20","100","500"):
                spec=dict(suite="mechanism",env=env,horizon=h)
                left,right=model+"/fixed/6",model+"/adaptive/6"
                a,b=[single(arms,**spec,arm=k) for k in (left,right)]
                d=single(pairs,**spec,arm_1=left,arm_2=right,family="filter")
                n=128 if model=="linear" else 384
                require(all(r["datasets"]=="42|202709" and int(r["n_total"])==n for r in (a,b)),
                        "Inconsistent development cells")
                row=dict(env=env,model=model,horizon=h,n=n)
                for name,r in (("fixed",a),("adaptive",b)):
                    for k in ("gain_pct","n_nonfinite","n_physical","n_latent","rel_l2","cvar10_pct",
                              "negative_rate","mean_cost"):
                        row[name+"_"+k]=r[k]
                for k in ("delta_gain_pp","absolute_saving","positive_rate","delta_adverse","delta_physical"):
                    for suffix in ("","_lo","_hi"):
                        row[k+suffix]=d[k+suffix]
                if a["gain_pct"] and b["gain_pct"]:
                    require(abs(float(a["gain_pct"])-float(b["gain_pct"])-float(d["delta_gain_pp"]))
                            <=1.e-5,"Paired order differs")
                else:
                    require(not d["delta_gain_pp"],"Filtered invalid scores")
                result.append(row)
    return result


def external(doc):
    require(doc["B"]==20000 and set(doc["results"])==set(EXTERNAL),"Missing external task")
    result=[]
    for env in EXTERNAL:
        z=doc["results"][env]["100"]
        q=[p for p in z["paired"] if "adjusted_project_gain_pp" in p]
        require(len(q)==3,"External question count changed")
        for left,right in QUERIES:
            p=single(q,method=left,reference=right)
            adj=p["adjusted_project_gain_pp"]
            require(adj["family_size"]==9 and abs(adj["confidence"]-(1-.05/9))<1.e-12,
                    "External multiplicity changed")
            d=p["project"]["design"]
            require((d["datasets"],d["training"],d["trajectories_per_dataset"])==(3,5,256),
                    "Invalid external pairing")
            lo,hi=adj["interval"] or (None,None)
            row=dict(env=env,left=left,right=right,adjusted_lo=lo,adjusted_hi=hi,decision=adj["sign"])
            for metric in ("project","native"):
                for k in ("delta_gain_pp","absolute_cost_saving","win_rate","delta_negative_or_nonfinite_rate"):
                    row.update(interval(metric+"_"+k,p[metric][k]))
                for side,name in (("left",left),("right",right),("linear","linear"),("dmdc","dmdc16")):
                    g=z["groups"][name][metric]
                    row[metric+"_"+side+"_gain"]=g["mean_gain_pct"]["estimate"]
            result.append(row)
    return result


def build(results,out):
    archive=results/"wave10_archive"
    w9=read(results/"wave9_statistical_audit.json")
    groups=dict(legacy=archive_comparison(w9,read(archive/"failure/summary.json")),
                e9=old_filter(w9),
                frozen=matched_filters(rows(archive/"planners/arms.csv"),rows(archive/"planners/pairs.csv")),
                external=external(read(archive/"external_confirm/statistics.json")))
    out.mkdir(parents=True,exist_ok=True)
    for label,data in groups.items():
        with (out/(label+".csv")).open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(data)
    return {k:len(v) for k,v in groups.items()}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    print(build(args.results,args.out or args.results/"wave10_archive/evidence"))
