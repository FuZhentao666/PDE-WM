"""Plot the entire affected pH subset in external KS, ordered by original fit label."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.plot_wave10_step import GRAY,INK,OCHRE,TEAL,rows,style,save
from scripts.wave10_report_format import lookup
from scripts.build_wave10_evidence import require
import matplotlib.pyplot as plt
import numpy as np


def changes(folder):
    train=lookup((r for r in rows(folder/"validation.csv") if r["env"]=="cg_ks" and r["method"]=="ph"),
                 "dataset label")
    policy=lookup((r for r in rows(folder/"by_block.csv") if r["env"]=="cg_ks" and r["arm"]=="ph"
                   and r["exposed"]=="1" and r["objective"]=="project"),"dataset label horizon")
    require(len(policy)==16 and len(train)==8 and all(r["original_epoch"]==r["revised_epoch"]=="60"
            for r in train.values()),"Unexpected validation schedule")
    labels=sorted(train,key=lambda k:int(k[1]))
    points=[]
    for key in labels:
        early,late=(policy[(*key,k)] for k in ("20","100"))
        require(all(float(r[k])==0 for r in (early,late) for k in ("original_failure","revised_failure")),
                "Alarm in the selected histories")
        vals=[float(train[key]["relative_change"]),float(early["change_gain"]),
              float(late["change_gain"]),float(late["change_cvar10"])]
        points.append(vals)
    m=np.asarray(points)
    require(np.isfinite(m).all() and m.shape==(8,4),"Missing fit or trajectory")
    return [k[1] for k in labels],m


def make(labels,m):
    style()
    fig,axes=plt.subplots(1,4,figsize=(12.8,4.85))
    fig.subplots_adjust(left=.081,right=.925,bottom=.18,top=.712,wspace=.36)
    fig.text(.032,.902,"ControlGym KS    /    Changes after replacing the overlapping training seeds",
             weight="bold",color=INK,fontsize=15)
    fig.text(.032,.832,"pH with adaptive filtering    ·    Same initialization, data and 256 test starts per row"
             "    ·    Both runs select epoch 60 in all eight pairs",color=GRAY,fontsize=10)
    specs=[("A   Validation loss","Relative change (%)",[-3,-1.5,0,1.5,3],(-3.3,3.45),2),
           ("B   Gain at 20","Change (pp)",[-.2,0,.2,.4,.6],(-.28,.68),2),
           ("C   Gain at 100","Change (pp)",[-200,-100,0],(-232,58),1),
           ("D   Lower 10% at 100","Change (pp)",[-600,-400,-200,0,200],(-760,240),1)]
    y=np.arange(8)
    for j,(ax,(title,units,ticks,bounds,places)) in enumerate(zip(axes,specs,strict=True)):
        vals=m[:,j]
        require(min(vals)>bounds[0] and max(vals)<bounds[1],"Data outside displayed range")
        ax.set_title(title,loc="left",pad=10)
        ax.set_ylim(7.63,-.61)
        ax.set_xlim(*bounds)
        ax.set_xticks(ticks)
        ax.set_yticks(y,labels if not j else [""]*8)
        ax.tick_params(axis="y",length=0,pad=6)
        ax.tick_params(axis="x",length=3)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(units)
        ax.grid(axis="x",lw=.6)
        ax.axvline(0,color=GRAY,lw=.95,zorder=2)
        for i,delta in enumerate(vals):
            if i%2==0:
                ax.axhspan(i-.48,i+.48,facecolor="#f1f5f8",zorder=0)
            color=OCHRE if (delta>0)==(j==0) else TEAL
            ax.plot([0,delta],[i,i],color=color,alpha=.7,linewidth=1.5,zorder=3)
            ax.scatter([delta],[i],color=color,s=25,edgecolor="white",lw=.6,zorder=5)
            ax.text(1.212,i,f"{delta:+.{places}f}".replace("-","−"),transform=ax.get_yaxis_transform(),
                    fontsize=8.4,color=INK,ha="right",va="center")
    axes[0].set_ylabel("Training label")
    fig.text(.033,.035,"Differences are revised minus original.",color=INK,fontsize=9.6)
    fig.text(.269,.035,"Teal indicates a lower loss or a higher gain.",color=TEAL,fontsize=9.6)
    fig.text(.552,.035,"The lower tail averages the worst tenth of gains in each block.",
             color=GRAY,fontsize=9.6)
    return fig


def draw(results,out):
    save(make(*changes(results/"wave10_archive/cg_epochs")),out,"cg_epochs")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    draw(a.results,a.out or a.results/"wave10_figures")
