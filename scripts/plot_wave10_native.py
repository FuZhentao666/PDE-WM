"""Compare two vetoes at their own prices without treating missing paths as successes."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.plot_wave10_step import style, save, rows, INK, GRAY, TEAL, OCHRE
from paper.wave10.review.native import TASKS, METHODS, CLOCKS, need

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np


def matrix(source):
    def select(table):
        t = {}
        for r in rows(source/(table+".csv")):
            if r["horizon"]!="100" or r["rule"]!=r["objective"]:
                continue
            key = (r["task"],r["proposal"],r["rule"])
            need(key not in t and r["starts"]=="8192","Expected one matched response per case")
            t[key] = r
        need(len(t)==36,"Incomplete control cohort")
        return t

    def measure(r,k,scale=1.):
        triple = [r[k+s] for s in ("","_lo","_hi")]
        if not any(triple):
            return None
        a,b,c = map(float,triple)
        need(np.isfinite((a,b,c)).all() and b<=c,"Invalid interval")
        return np.array((a,b,c))*scale

    checks,outputs = select("checks"),select("policies")
    data={}
    for task in TASKS:
        for method in METHODS:
            for rule in CLOCKS:
                k = task,method,rule
                a,b = checks[k],outputs[k]
                rate = measure(a,"reversal_rate",100)
                need(int(a["violations"])==0 and int(a["clean_reversals"])<=int(a["reversals"])
                     and np.isclose(rate[0],100*int(a["reversals"])/8192),"Bad event count")
                local,gain = measure(a,"local"),measure(b,"gain")
                need((local is None)==(gain is None)==bool(int(b["invalid"])),"Missing case suppressed")
                data[k] = local,gain,rate
    return data


def draw(results,out):
    style()
    data = matrix(results/"wave10_archive/cg_veto")
    fig,axes = plt.subplots(3,3,figsize=(10.4,8.6))
    fig.subplots_adjust(left=.177,right=.966,bottom=.135,top=.832,hspace=.33,wspace=.225)
    titles = ("A    Local savings (%)","B    Gain over zero (%)","C    Starts with reversals (%)")
    labels = ("C","S","D","FIR","Linear","Field")
    colors = (TEAL,OCHRE)
    marks = ("o","s")
    for j,task in enumerate(TASKS):
        for i,ax in enumerate(axes[j]):
            if j==0:
                ax.set_title(titles[i],loc="left",pad=10,fontsize=10.3)
            ax.set_ylim(5.6,-.6)
            ax.set_yticks(range(6),labels if i==0 else [""]*6)
            ax.tick_params(axis="y",length=0,pad=7)
            ax.tick_params(axis="x",labelsize=8.3,length=0,pad=4)
            ax.spines["left"].set_visible(False)
            ax.xaxis.grid(True)
            for y in (.5,1.5,2.5,3.5,4.5):
                ax.axhline(y,color="#eff2f5",lw=.65,zorder=-1)
            if i==0:
                ax.set_ylabel(("Burgers","Allen–Cahn","KS")[j],labelpad=25,fontweight="bold",fontsize=10)
            if i==2:
                ax.set_xlim(-3.5,103.5)
                ax.set_xticks([0,25,50,75,100])
            else:
                ax.axvline(0,color=GRAY,lw=.8)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=4,min_n_ticks=2,steps=[1,2,2.5,5,10]))
                ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
                ax.margins(x=.10)
            for a,m in enumerate(METHODS):
                for k,r in enumerate(CLOCKS):
                    y = a+(-.155,.155)[k]
                    x = data[task,m,r][i]
                    if x is None:
                        ax.text(.025,y,"NA",color=colors[k],va="center",fontsize=7.4,
                                transform=ax.get_yaxis_transform())
                    else:
                        mid,lo,hi = x
                        ax.plot([lo,hi],[y,y],color=colors[k],lw=1.7,solid_capstyle="round")
                        ax.scatter(mid,y,s=20,marker=marks[k],color=colors[k],edgecolors="white",
                                   linewidths=.45,zorder=4)
    fig.text(.042,.952,"When does a locally cheaper command lose over 100 decisions?",
             fontsize=14.7,weight="bold",color=INK)
    fig.text(.042,.915,"ControlGym    /    32 frozen fits × 256 starts per task    /    Mean and pointwise 95% block interval",
             color=GRAY,fontsize=9.5)
    items = [Line2D([],[],color=c,marker=m,lw=1.35,label=s) for c,m,s in zip(colors,marks,
             ("Project charge after the transition","Native charge before the transition"),strict=True)]
    fig.legend(handles=items,bbox_to_anchor=(.48,.093),loc="center",ncol=2,frameon=False,fontsize=9.1)
    fig.text(.042,.048,"Each rule is scored on its own objective. A reversal requires a positive local sum and a total cost above zero control.",
             fontsize=8.55,color=GRAY)
    fig.text(.042,.022,"All 8,192 assigned starts remain per row. Two KS fields match historical inputs at single precision. Field uses the true state.",
             fontsize=8.55,color=GRAY)
    save(fig,out,"cg_veto")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path,default=ROOT/"results/wave10_figures")
    args = p.parse_args()
    draw(args.results,args.out)
