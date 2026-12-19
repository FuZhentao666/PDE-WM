"""Certify the bounded greedy counterexample and a feasible reset constraint."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_forced as law
from scripts.plot_wave10_step import GRAY, INK, TEAL, OCHRE, STROKE, save, style
import matplotlib.pyplot as plt

AT=(1,20,50,100,200,500)


def verify():
    data={p:law.run(p) for p in law.POLICIES}
    orbit=law.orbit()
    report=dict(rate=str(law.Q),fee=str(law.R),box=str(law.BOX),load=list(map(str,law.LOAD)),
                exact_limit=orbit,steps={},spatial=[])
    marks=[]
    for p,rows in data.items():
        changes=[r["period"] for l,r in zip(rows,rows[1:]) if l["sign"]!=r["sign"]]
        greedy=p=="greedy"
        law.require(changes==([69,70,72,74,75] if greedy else []) and rows[0]["sign"]>0,
                    "Unexpected sign sequence")
        law.require(min(r["local"] for r in rows)>0,"Nonpositive local saving")
        if greedy:
            law.require(orbit["triples_after"]==75 and all(r["saturated"] for r in rows) and
                        all(r["sign"]<0 for r in rows[74:77]),"Prefix bound failed")
        report["steps"][p]=dict(changes=changes,positive_local=len(rows),
            saturated=sum(r["saturated"] for r in rows),peak_u=max(abs(r["u"]) for r in rows),
            gains=[{"period":h,"gain":rows[h-1]["gain"]} for h in AT])
        marks.append([[r["gain"],r["u"]] for r in rows])
    target=np.asarray(marks).transpose(1,0,2)
    old=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for n,steps,limit,tol in ((16,4,4.e-7,3.e-10),(32,8,4.e-8,3.e-11)):
            sample=law.spatial(n,steps)
            err=np.max(np.abs(target-sample),axis=(0,1))
            print("Grid, RK4 steps, max gain error, command error",n,steps,*err)
            law.require(sample.shape==target.shape and np.all(err<[limit,tol]) and
                        np.array_equal(np.sign(target[...,0]),np.sign(sample[...,0])),
                        "Field check failed")
            report["spatial"].append(dict(side=n,steps=steps,comparisons=len(data)*len(target),
                gain_error_below_pp=limit,command_error_below=tol,sign_mismatches=0))
    finally:
        torch.set_num_threads(old)
    return report,data


def causal():
    env={p:law.enclose(p) for p in law.LAGGED}
    exact=env["robust"]
    law.require(all(t["gain_low"]==t["gain_high"] for t in exact) and
                all(t["gain_low"]>0 for t in exact[3:]) and exact[-1]["gain_low"]>16 and
                env["clip"][-1]["gain_high"]<-8,"Causal performance bound failed")
    law.require(all(a["gap_low"]==a["gap_high"]==b["gap_low"]==b["gap_high"]
                    for a,b in zip(exact,env["reset"])),"The two reset paths disagree")
    # Compare the causal implementation against the independent enclosure.
    # All commands until t-1 and probe values until x_(t-1) are allowed.
    for p in law.LAGGED:
        x=z=cost=law.F(0)
        obs=[law.NOISE]
        u=[]
        for i,point in enumerate(env[p]):
            a=law.lag_action(p,obs,u)
            u.append(a)
            f=law.LOAD[i%3]
            z=law.Q*z+f
            x=law.Q*x+f+a
            cost+=x*x/2+law.R*a*a
            obs.append(x+law.NOISE*(-1)**(i+1))
            gain=100*(point["zero"]-cost)/point["zero"]
            law.require(abs(a)<=law.BOX and point["gap_low"]<=z-x<=point["gap_high"]
                        and point["gain_low"]<=gain<=point["gain_high"],"Observation or action off by one")
    caps=[law.certify_caps(warmup=h) for h in (3,0)]
    report=dict(noise=str(law.NOISE),exact_coincidence_reset=True,proportional_caps=caps,
                gains={p:[[i+1,float(t["gain_low"]),float(t["gain_high"])]
                          for i,t in enumerate(data) if i+1 in AT] for p,data in env.items()})
    print("Causal H500",report["gains"]["robust"][-1],"certified leaves",[d["boxes"] for d in caps])
    return report,[{k:float(v) if isinstance(v,law.F) else v for k,v in t.items()}
                   for path in env.values() for t in path]


def draw(report,data,out):
    style()
    fig,(a,b)=plt.subplots(1,2,figsize=(12.1,5.56),gridspec_kw={"width_ratios":[1.32,1.]})
    fig.subplots_adjust(left=.078,right=.967,bottom=.23,top=.736,wspace=.25)
    fig.text(.035,.92,"Action limits can turn local improvements into persistent losses",size=16,weight="bold")
    fig.text(.036,.85,"Forced shear    /    One decay rate (0.9)    /    One noiseless probe    /    Same action bound (±0.1)",
             color=GRAY,size=10.3)
    for ax in (a,b):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(left=False,bottom=False,pad=5,labelsize=9.5)
        ax.grid(axis="y",color=STROKE,linewidth=.65)
        ax.axhline(0,color=GRAY,lw=.85)
        ax.set_axisbelow(True)
    a.set_title("A    Cumulative gain over zero (%)",loc="left",fontsize=11,weight="bold",pad=12)
    a.set_xlim(0,558)
    a.set_xticks([1,75,200,300,400,500])
    a.set_ylim(-25,49)
    a.set_xlabel("Horizon in decisions",labelpad=8)
    for p,color,tag,x,y in (("guard",TEAL,"With reset constraint",217,26),
                           ("greedy",OCHRE,"Greedy",235,-5)):
        v=np.array([r["gain"] for r in data[p]])
        a.plot(np.arange(1,501),v,color=color,lw=1.95)
        a.text(x,y,tag,color=color,weight="bold",size=9.6)
        a.text(505,v[-1],f"{v[-1]:+.1f}".replace("-","−"),size=9.4,color=color,va="center",weight="bold")
    b.set_title("B    Savings at 500 decisions (cost units)",loc="left",fontsize=11,weight="bold",pad=12)
    b.set_xticks([0,1],["Against local zero\n(summed)","Against zero from\nthe initial state"])
    b.set_ylim(-17,29)
    for p,color,offset in (("greedy",OCHRE,-.174),("guard",TEAL,.174)):
        row=data[p][-1]
        for j,metric in enumerate(("total_local","saving")):
            v=row[metric]
            b.bar(j+offset,v,width=.303,color=color)
            b.text(j+offset,v+np.sign(v)*1.7,f"{v:+.2f}".replace("-","−"),ha="center",va="center",size=9.6,color=INK)
    fig.text(.036,.075,"Both policies lower cost at every decision relative to taking no action at the current state. Only the upper curve stays positive.",
             size=9.2)
    fig.text(.036,.031,"The constraint keeps the next command that can return to the untreated path feasible. All comparisons use the same periodic forcing.",
             size=9.2,color=GRAY)
    save(fig,out,"forced")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    root=p.parse_args().results
    folder=root/"wave10_archive/theory"
    folder.mkdir(parents=True,exist_ok=True)
    report,data=verify()
    report["causal"],bounds=causal()
    with (folder/"forced.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,list(data["greedy"][0]),lineterminator="\n")
        w.writeheader()
        for p in law.POLICIES:
            w.writerows(data[p])
    with (folder/"forced_causal.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,list(bounds[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(bounds)
    (folder/"forced.json").write_bytes((json.dumps(report,indent=2,allow_nan=False)+"\n").encode())
    draw(report,data,root/"wave10_figures")
    print("Limiting gain",report["exact_limit"]["gain_limit"])


if __name__=="__main__":
    main()
