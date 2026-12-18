"""Compare the fixed opposite replays against their untreated paths."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.plot_wave10_step import rows,save,style,BLUE,OCHRE,INK,TEAL,GRAY,STROKE
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def draw(results,out):
    stats = rows(results/"wave10_archive/signed_costs/summary.csv")
    s = {(r["environment"],int(r["jet"]),int(r["start"]),int(r["stop"]),r["metric"]):r for r in stats}
    if len(s)!=len(stats) or any(r["blocks"]!="32" or r["missing_blocks"]!="0" for r in stats):
        raise ValueError("Incomplete signed panel")
    style()
    fig,axes=plt.subplots(1,3,figsize=(14.,5.85))
    fig.subplots_adjust(top=.722,bottom=.27,left=.076,right=.96,wspace=.355)
    fig.text(.035,.923,"When do opposite command sequences both beat zero?",size=17.8,weight="bold")
    fig.text(.036,.851,"Opposite actions, identical effort    /    8,192 starts per flow    /    Same frozen filter    /    Exploratory analysis of the original phase panel",size=10,color=GRAY)
    series=[("jets",0,BLUE,"o"),("jets",4,BLUE,"s"),("turb",0,OCHRE,"o"),("turb",4,OCHRE,"s")]
    handles=[Line2D([],[],color=c,marker=m,lw=1.6,ls="--" if j else "-",ms=4.8,label=f"{e.title()}, shift {j}") for e,j,c,m in series]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.105),frameon=False,ncol=4,fontsize=9.2)
    for col,(ax,label,metric) in enumerate(zip(axes,
             ("A   Convexity violated","B   Both signs save over 1%","C   Both signs save over 1%"),
             ("nonconvex_margin","two_wins_one","two_wins_one"))):
        ax.set_title(label,loc="left",pad=13)
        ax.set_ylabel("Share of starts (%)" if not col else "")
        ax.set_ylim((-2,55) if col==0 else (-1.3,32.5))
        ax.set_xlim(-.32,4.32)
        ax.grid(axis="y",color=STROKE)
        ax.axhline(0.,color=INK,lw=.7)
        ax.set_xlabel("Cumulative decisions" if col<2 else "Scored window (decisions)",labelpad=8)
        ticks=[20,50,100,200,500]
        starts=([0]+ticks[:-1]) if col==2 else [0]*5
        ax.set_xticks(range(5),[f"{a+1}–{b}" if col==2 else str(b) for a,b in zip(starts,ticks)],fontsize=8)
        for i,(e,j,c,m) in enumerate(series):
            values=np.array([[100.*float(s[e,j,a,b,metric][k]) for a,b in zip(starts,ticks)]
                             for k in ("mean","ci_low","ci_high")])
            v,lo,hi=values
            x=np.arange(5)+(-.056 if j==0 else .056)
            ax.errorbar(x,v,yerr=[v-lo,hi-v],c=c,marker=m,mfc="white" if j else c,
                        capsize=2.,ls="--" if j else "-",lw=1.55,ms=4.8,elinewidth=.95)
    fig.text(.036,.066,"A compares the untreated cost with the average of the two controlled costs. B and C require each controlled cost to fall by more than 1% after allowing for summation error.",color=GRAY,size=8.6)
    fig.text(.036,.027,"Pointwise 95% intervals resample whole blocks. The final panel scores successive windows along the same three trajectories. No states are reset at a window boundary.",color=GRAY,size=8.6)
    save(fig,out,"signed_costs")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--out",type=Path,default=ROOT/"results/wave10_figures")
    args=parser.parse_args()
    draw(args.results,args.out)
