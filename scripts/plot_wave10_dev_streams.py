"""Check and plot both random stream corrections across the full Turb screen."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.plot_wave10_step import GRAY,INK,OCHRE,TEAL,rows,save,style
from scripts.wave10_report_format import lookup
from scripts.build_wave10_evidence import require
import matplotlib.pyplot as plt
import numpy as np

H=(20,50,100,200,500)
RULES=("original","drive","sample")
COLORS=(GRAY,TEAL,OCHRE)
LABELS=("Original","Change forcing","Change sampling and noise")


def check(endpoints,changes):
    fields="objective coverage scale horizon rule metric"
    values=lookup(endpoints,fields)
    delta=lookup(changes,fields)
    configs=sorted({k[:3] for k in values})
    require(len(configs)==32 and len(values)==5760 and len(delta)==3840,
            "Missing development records")
    gains=np.empty((3,5,32))
    moves=np.empty((2,2,32))
    for i,c in enumerate(configs):
        for j,r in enumerate(RULES):
            for k,h in enumerate(H):
                gains[j,k,i]=float(values[c+(str(h),r,"gain")]["estimate"])
            if not j:
                continue
            for b,m in enumerate(("gain","cvar10")):
                key=c+("500",r,m)
                d=float(delta[key]["estimate"])
                ref=float(values[c+("500","original",m)]["estimate"])
                require(abs(d-float(values[key]["estimate"])+ref)<1e-9,
                        "Inconsistent difference at 500")
                moves[j-1,b,i]=d
    require(np.isfinite(gains).all() and np.isfinite(moves).all(),"Nonfinite development estimates")
    return gains,moves


def read(folder):
    return check(rows(folder/"endpoints.csv"),rows(folder/"changes.csv"))


def make(gains,moves):
    style()
    fig,(a,b)=plt.subplots(1,2,figsize=(11.8,5.15),gridspec_kw={"width_ratios":[1.38,1]})
    fig.subplots_adjust(left=.075,right=.976,bottom=.205,top=.745,wspace=.235)
    fig.text(.027,.91,"Turb development    /    Gains reverse under all three training schedules",
             weight="bold",color=INK,fontsize=15)
    fig.text(.027,.845,"Eight feedback fits × four action scales    ·    One training label    ·    "
             "Same 32 starts in every configuration",color=GRAY,fontsize=10)
    a.set_title("A   Mean gain for each configuration",loc="left",pad=11)
    b.set_title("B   Change at 500 decisions",loc="left",pad=11)
    require(np.all((gains>-41)&(gains<11)) and np.all((moves[:,0]>-5.3)&(moves[:,0]<4.7))
            and np.all((moves[:,1]>-15)&(moves[:,1]<23)),"Clipped data")
    require(np.all(gains[:,0]>0) and np.all(gains[:,3:]<0),"Unexpected long-run signs")
    for ax in (a,b):
        ax.grid(axis="y")
        ax.axhline(0,color=GRAY,lw=.9,zorder=1)
        ax.tick_params(length=2)
    for j,(color,label,shape) in enumerate(zip(COLORS,LABELS,("o","o","^"),strict=True)):
        for k,ys in enumerate(gains[j]):
            # A narrow, deterministic offset makes repeated specifications visible.
            x=k+.218*(j-1)+.067*np.sin(np.arange(32)*2.39996)
            a.scatter(x,ys,s=13 if j<2 else 18,marker=shape,fc=color,ec="white",
                      lw=.25,alpha=.83,label=label if k==0 else None,zorder=3)
        if j:
            b.scatter(*moves[j-1],s=32 if j==1 else 39,marker=shape,fc=color,ec="white",
                      lw=.5,alpha=.88,zorder=3)
    a.set_xticks(range(5),H)
    a.set_xlim(-.51,4.51)
    a.set_ylim(-41,11)
    a.set_ylabel("Gain over zero control (%)")
    a.set_xlabel("Decisions scored")
    b.axvline(0,color=GRAY,lw=.9,zorder=1)
    b.set_xlabel("Change in mean gain (pp)")
    b.set_ylabel("Change in lower 10% mean (pp)")
    b.set_xlim(-5.3,4.7)
    b.set_ylim(-15,23)
    a.legend(loc="lower left",frameon=False,borderpad=.26,handletextpad=.22,markerscale=1.35,labelspacing=.66)
    fig.text(.028,.046,"Each point uses one configuration. Changes subtract the original gain for the same configuration."
             "   pp = percentage points.",color=GRAY,fontsize=9.4)
    return fig


def draw(results,out):
    save(make(*read(results/"wave10_archive/dev_streams")),out,"dev_streams")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    draw(args.results,args.out or args.results/"wave10_figures")
