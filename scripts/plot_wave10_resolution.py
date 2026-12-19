"""Marginal and intersecting successes under independent numerical solvers."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.plot_wave10_step import INK,GRAY,TEAL,OCHRE,STROKE,style,rows,save
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

AXES=("half","quarter","low","wide","fine","original","three","all_five")
LABELS=("Native, dt / 2","Native, dt / 4","RK4, K = 21","RK4, K = 42","RK4, K = 42, half step",
        "Both native","All three RK4","All five")
MODES=(("own",TEAL,"o","Original command"),("swap",OCHRE,"s","Transferred command"))


def read(folder):
    a={}
    for r in rows(folder/"agreement.csv"):
        if r["horizon"]!="500":
            continue
        k=(r["env"],r["source"],r["metric"])
        v=np.array([float(r[u]) for u in ("mean","ci_low","ci_high")])*100
        if k in a or not np.isfinite(v).all() or r["blocks"]!="32" or r["missing_blocks"]!="0":
            raise ValueError("Invalid summary cell")
        a[k]=v
    return a


def draw(results,out):
    style()
    a=read(results/"wave10_archive/resolution")
    fig,axes=plt.subplots(1,2,figsize=(10.3,5.85))
    fig.subplots_adjust(left=.201,right=.968,bottom=.253,top=.751,wspace=.139)
    fig.text(.036,.933,"Do opposite commands still help the same start?",size=16,weight="bold")
    fig.text(.036,.88,"Both signs must save more than 1% over zero after 500 decisions. Each flow reuses the same 2,048 starts.",color=GRAY,size=10)
    handles=[Line2D([],[],color=c,marker=m,label=t,markersize=6,lw=1) for _,c,m,t in MODES]
    fig.legend(handles=handles,ncol=2,loc="upper right",bbox_to_anchor=(.97,.84),frameon=False)
    hi=max(a[e,s,k][2] for e in ("turb","jets") for s,*_ in MODES for k in AXES)
    xmax=max(5.,5*np.ceil(hi/5))
    for ax,e in zip(axes,("turb","jets")):
        ax.set_title(e.capitalize(),loc="left",size=12)
        ax.set_ylim(7.6,-.6)
        ax.axhspan(4.5,7.6,color="#f1f5f8",zorder=0)
        ax.set_yticks(range(8),LABELS if e=="turb" else [""]*8)
        ax.set_xlim(-.03*xmax,xmax*1.15)
        ax.grid(axis="x",color=STROKE)
        ax.tick_params(length=0,pad=7)
        ax.set_xlabel("Matched starts meeting the threshold (%)",labelpad=8)
        ax.spines["left"].set_visible(False)
        for j,(s,color,symbol,_) in enumerate(MODES):
            for i,k in enumerate(AXES):
                y=i+.155*(2*j-1)
                z,l,h=a[e,s,k]
                ax.plot([l,h],[y,y],color=color,lw=1.35)
                ax.plot(z,y,marker=symbol,markersize=4.7,color=color)
                ax.text(h+xmax*.024,y,f"{z:.1f}",fontsize=7.8,color=color,va="center")
    fig.text(.036,.097,"The shaded rows require joint success at every indicated scheme. Bars show 95% descriptive intervals from 32 whole blocks.",size=9)
    fig.text(.036,.051,"RK4 uses a band-limited common input. K is the largest retained wavenumber on each axis. No independent starts were added.",color=GRAY,size=8.6)
    save(fig,out,"resolution")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path,default=ROOT/"results/wave10_figures")
    a=p.parse_args()
    draw(a.results,a.out)
