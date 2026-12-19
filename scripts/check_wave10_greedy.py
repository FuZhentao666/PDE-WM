"""Exact and spatial checks for the one-sensor greedy control examples."""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction as F
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_greedy as law
from scripts.plot_wave10_step import GRAY, INK, TEAL, BLUE, OCHRE, STROKE, save, style

SHAPE=((16,1),(32,2))
FAST=((16,128),(32,256))


def check_field(panel,rows,clocks,tol):
    q=F(panel["q"])
    reference=np.array([r["gain"] for r in rows])
    checks=[]
    for n,steps in clocks:
        result=law.spatial(q,panel["initial"],n,steps,len(rows))
        error=np.max(np.abs(reference-result[:,0]))
        print("Modes, grid, steps/period, max gain error (pp)",len(panel["initial"]),n,steps,error)
        law.require(np.isfinite(result).all() and np.max(np.abs(result[:,1]))<1. and error<tol,
                    "Spatial dynamics or one-probe feedback discrepancy")
        law.require(np.array_equal(np.sign(reference),np.sign(result[:,0])),"Spatial prefix reversal")
        checks.append(dict(grid=n,steps_per_period=steps,periods=len(rows),sign_mismatches=0,
                           verified_absolute_error_below_pp=tol))
    return checks


def verify():
    two=law.exact()
    samples=two.pop("samples")
    three=law.three()
    old=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        two["field"]=check_field(two,samples,SHAPE,1.e-8)
        three["field"]=check_field(three,three["steps"],FAST,5.e-7)
    finally:
        torch.set_num_threads(old)
    certificates=[]
    for h in (2,3,10,20,50,100,200,500,1000):
        q=F(100*h-1,100*h)
        x,margin=law.finite_witness(q,h)
        law.require(margin>0 and sum(v*v for v in x)<1,"Finite witness lost its margin")
        certificates.append(dict(horizon=h,q=str(q),inverse_margin_lower=float(margin)))
    return dict(two=two,three=three,finite=certificates),samples


def draw(report,rows,out):
    style()
    fig,axes=plt.subplots(1,2,figsize=(12.6,5.6),gridspec_kw={"width_ratios":[1.43,1.]})
    fig.subplots_adjust(left=.069,right=.974,bottom=.231,top=.735,wspace=.205)
    fig.text(.029,.921,"An exact one-step minimizer can raise cumulative cost",size=16.6,weight="bold")
    fig.text(.030,.854,"One noiseless sensor    /    One scalar actuator    /    Periodic viscous shear    /    No background forcing",
             color=GRAY,size=10.2)
    a,b=axes
    for ax in axes:
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(left=False,bottom=False,pad=5,labelsize=9.2)
        ax.grid(axis="y",color=STROKE,linewidth=.65)
        ax.axhline(0,color=GRAY,lw=.85)
        ax.set_axisbelow(True)
        ax.set_xlabel("Horizon in decisions",size=10,labelpad=8)
    t=np.array([v["period"] for v in rows])
    y=np.array([v["gain"] for v in rows])
    a.set_title("A    Two decay rates",loc="left",fontsize=11,weight="bold",pad=12)
    a.set_xlim(0,1200)
    a.set_xticks([1,245,500,750,1031,1200])
    a.set_xticklabels(["1","245","500","750","1,031","1,200"])
    a.set_ylabel("Cumulative gain over zero (%)",size=10,labelpad=6)
    a.set_yticks([-4,0,4,8,12,16])
    a.set_ylim(-5,17.5)
    a.plot(t,y,lw=2.2,color=TEAL)
    a.fill_between(t,0,y,where=y<0,color="#f6e9da")
    a.plot(t[y<0],y[y<0],lw=2.3,color=OCHRE)
    for h in (1,500):
        color=TEAL if h==1 else OCHRE
        a.scatter(h,y[h-1],s=32,color=color,clip_on=False,zorder=4)
        a.annotate(f"{y[h-1]:+.2f}%".replace("-","−"),(h,y[h-1]),
                   xytext=(9 if h==1 else -41,-1 if h==1 else 16),textcoords="offset points",
                   size=10,color=color,weight="bold")
    a.text(680,11.4,"Loss from 245 through 1,030",size=10,ha="center",color=OCHRE,weight="bold")
    a.text(680,9.15,"Infinite-horizon gain   +4.44%",size=9.6,ha="center",color=TEAL)
    b.set_title("B    Three decay rates",loc="left",fontsize=11,weight="bold",pad=12)
    v=report["three"]["steps"][:6]
    h=[z["period"] for z in v]
    g=[z["gain"] for z in v]
    b.bar(h,g,width=.68,color=[TEAL if x>0 else OCHRE for x in g],zorder=3)
    b.set_xticks(h)
    b.set_xlim(.25,6.7)
    b.set_ylim(-.008,.016)
    b.set_yticks([-.005,0,.005,.010,.015])
    b.set_ylabel("Cumulative gain over zero (%)",size=10,labelpad=6)
    b.text(2.05,.0115,"Loss at every finite horizon ≥ 2",size=9.7,color=OCHRE,weight="bold")
    b.text(2.05,.009,"Exact tie at infinite horizon",size=9.4,color=INK)
    fig.text(.030,.070,"Every accepted command minimizes the next field energy plus quadratic effort. Positive gain means lower cost than the untreated trajectory.",
             fontsize=9.3)
    fig.text(.030,.027,"The axes have different scales. Integer and rational calculations fix the signs. A tail bound covers horizons beyond the computed prefix.",
             fontsize=9.2,color=GRAY)
    save(fig,out,"greedy")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    dest=p.parse_args().results
    report,rows=verify()
    folder=dest/"wave10_archive/theory"
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"greedy.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (folder/"greedy.json").write_bytes((json.dumps(report,indent=2,allow_nan=False)+"\n").encode())
    draw(report,rows,dest/"wave10_figures")
    print("Exact thresholds",report["two"]["changes"],"three-rate tail from",report["three"]["tail_from"])


if __name__=="__main__":
    main()
