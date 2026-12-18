"""Render the reconditioned-step evidence using the public per-window table."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
INK="#142C41"
BLUE="#3166A0"
TEAL="#007B76"
OCHRE="#AD570F"
GRAY="#657889"
RED="#B43942"
STROKE="#D9E1E8"


def rows(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def style():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"font.weight":"normal",
        "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#A5B5C1",
        "axes.labelcolor":INK,"axes.titlesize":11,"axes.titleweight":"bold","axes.titlecolor":INK,
        "xtick.color":"#445E71","ytick.color":"#445E71","axes.labelsize":9,
        "axes.axisbelow":True,"axes.grid":False,"grid.color":STROKE,"grid.linewidth":.6,
        "text.color":INK,"figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white",
        "pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none"})


def save(fig,out,name):
    out.mkdir(exist_ok=True,parents=True)
    fig.savefig(out/(name+".png"),dpi=190)
    plt.close(fig)


def draw(results,out):
    style()
    folder=results/"wave10_archive/failure"
    windows=rows(folder/"step_intervals.csv")
    cohort=[r for r in windows if r["phase"]=="e4_check" and r["window"]=="breach"]
    if len(cohort)!=325 or len(windows)!=2676:
        raise ValueError("Missing conditional repeats")
    def val(k):
        return np.array([float(r[k]) for r in cohort])
    fig,ax=plt.subplots(1,3,figsize=(13.,4.5))
    fig.subplots_adjust(left=.071,right=.975,bottom=.245,top=.72,wspace=.51)
    fig.text(.035,.914,"What changes at the first excessive rise in vorticity?",fontsize=16,weight="bold",ha="left")
    fig.text(.036,.837,"325 original controller histories with a finite breach   /   324 Jets, 1 Turb   /   Same state, forcing, action and control period",color=GRAY,fontsize=10)
    a,b,c=ax
    a.set_title("A   Energy accounting",loc="left",pad=10)
    labels=("Viscous","Spatial","Forcing","Temporal")
    ypos=np.arange(4)
    for j,(term,col) in enumerate(zip(("viscous","spatial","work","temporal"),(BLUE,GRAY,TEAL,RED))):
        lo,mid,hi=np.percentile(val(term+"_share"),[10,50,90])*100
        a.plot([lo,hi],[j,j],color=col,lw=3,solid_capstyle="round")
        a.scatter([mid],[j],s=48,c=col,zorder=3,edgecolor="white",lw=.8)
        text=f"{mid:+.1f}%" if abs(mid)>.01 else "≈ 0%"
        a.text(hi+7,j,text,va="center",fontsize=8.5,color=col,weight="bold")
    a.set_xlim(-72,223)
    a.set_ylim(-.56,3.55)
    a.axvline(0,color=INK,lw=.75,zorder=1)
    a.set_yticks(ypos,labels)
    a.set_xticks([-50,0,50,100,150,200])
    a.grid(axis="x")
    a.set_xlabel("Share of enstrophy change (%)",labelpad=6)
    b.set_title("B   Rerun just that period",loc="left",pad=10)
    ref=(1,2,4,8,16)
    x=np.arange(len(ref))
    z=np.stack([val("excess_"+str(r)) for r in ref],1)
    lo,med,hi=np.percentile(z,[10,50,90],axis=0)
    b.fill_between(x,lo,hi,color=BLUE,alpha=.13,lw=0)
    b.plot(x,med,color=BLUE,lw=1.9,marker="o",markersize=5)
    b.axhline(0.,color=INK,lw=.9)
    b.set_xticks(x,["1","2","4","8","16"])
    b.set_xlim(-.15,4.15)
    b.set_ylim(-2,8.5)
    b.set_ylabel("RMS growth minus actual input allowance")
    b.set_xlabel("Substep multiplier",labelpad=6)
    b.grid(axis="y")
    if (z[:,1:]<=0).all():
        b.text(.36,3.05,f"{int((z[:,0]>0).sum())} above at 1×",color=RED,weight="bold",fontsize=8.75)
        b.text(1.18,.78,"0 above from 2×",color=TEAL,weight="bold",fontsize=8.75)
    c.set_title("C   Frozen velocity warning",loc="left",pad=10)
    corner=rows(folder/"corner_paths.csv")
    groups=[("Jets","ph","Jets · pH"),("Jets","gru","Jets · GRU"),("Jets","linear","Jets · Linear"),("Turb",None,"Turb · all")]
    for j,(flow,method,title) in enumerate(groups):
        group=[r for r in corner if r["phase"]=="e4_check" and r["environment"]==flow.lower()
               and (method is None or r["method"]==method)]
        n=len(group)
        count=np.array([sum(int(r["predicted"]) and int(r["label"])==b for r in group) for b in (1,0)])
        if any(int(r["label"]) and not int(r["predicted"]) for r in group):
            raise ValueError("A missed event requires explicit display")
        where=3-j
        for m,(v,col) in enumerate(zip([*count,n-sum(count)],[RED,"#E0AA63",STROKE])):
            c.barh(where,v/n,height=.46,left=count[:m].sum()/n,color=col,edgecolor="none")
        c.text(.0,where+.34,title,fontsize=8.8,va="bottom",ha="left",color=INK)
        c.text(1.,where+.34,f"{count[0]} / {n} breached",fontsize=8.5,va="bottom",ha="right",color=GRAY)
    c.set_ylim(-.52,3.8)
    c.set_xlim(0,1)
    c.set_xticks(np.linspace(0,1,5))
    c.xaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
    c.set_yticks([])
    c.spines["left"].set_visible(False)
    c.set_xlabel("Fraction of all assigned histories",labelpad=6)
    items=[mpl.patches.Patch(color=col,label=label) for col,label in ((RED,"Hit"),("#E0AA63","False alarm"),(STROKE,"No alarm"))]
    c.legend(handles=items,frameon=False,ncol=3,loc="lower center",bbox_to_anchor=(.5,-.43),
             fontsize=8.2,handlelength=1.15,columnspacing=1.1)
    fig.text(.035,.057,"A–B show medians and 10th–90th percentiles across selected intervals. Viscosity can offset temporal input.",fontsize=8.6,color=GRAY)
    save(fig,out,"step_intervention")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    draw(a.results,a.out or a.results/"wave10_figures")
