"""Plot the controlled orientation change on the registered fine grid."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.plot_wave10_step import rows,style,save,BLUE,TEAL,OCHRE,INK,GRAY,STROKE
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

SHOW=(("clip","Clipped one-step",OCHRE,"o"), ("linear","Proportional 0.14",GRAY,"s"),
      ("robust","Reset with penalty",TEAL,"D"), ("plan","Three-step MPC",BLUE,"^"))
LABELS=("No background","1 / 16","1 / 4","1")


def extract(source):
    result={}
    for row in source:
        if (row["scheme"],row["info"],row["phase"],row["horizon"])!=("fine","noisy","mean","500"):
            continue
        key=(row["axis"],float(row["amplitude"]),row["rule"])
        vals=[float(row[k]) if row[k] else np.nan for k in ("gain","gain_lo","gain_hi")]
        if (key in result or row["n"]!="32" or not (np.isfinite(vals).all() or np.isnan(vals).all())
                or vals[1]>vals[2]):
            raise ValueError("Unpaired or repeated rotation statistic")
        result[key]=vals
    if len(result)!=49:
        raise ValueError("Need the 49 fine-grid comparisons")
    return result


def draw(root,out):
    stats=extract(rows(root/"wave10_archive/shear/policy.csv"))
    style()
    fig,axes=plt.subplots(1,2,figsize=(11.6,6.5),sharex=True,sharey=True)
    fig.subplots_adjust(left=.152,right=.964,bottom=.217,top=.731,wspace=.19)
    fig.text(.032,.925,"Rotating the background while keeping the actuator fixed",size=16.2,weight="bold")
    order=[Line2D([],[],color=color,marker=symbol,ls="none",label=name,markersize=5.3)
           for _,name,color,symbol in SHOW]
    fig.legend(handles=order,ncol=4,frameon=False,loc="upper left",bbox_to_anchor=(.021,.89),
               fontsize=10,handletextpad=.25,columnspacing=2.4)
    for ax,(axis,title) in zip(axes,(("parallel","A    Parallel shear"),("transverse","B    Transverse flow"))):
        ax.set_title(title,loc="left",pad=11)
        ax.tick_params(axis="y",length=0,pad=11)
        ax.set_ylim(3.5,-.5)
        ax.set_yticks(range(4),LABELS)
        ax.set_xlabel("Cumulative gain over zero at 500 decisions (%)",labelpad=9)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x",ls=":",color=STROKE)
        ax.axvline(0,lw=.9,color=INK)
        for i,a in enumerate((0.,.0625,.25,1.)):
            if i%2==0:
                ax.axhspan(i-.5,i+.5,facecolor="#f1f5f6",zorder=-2)
            for j,(rule,_,color,marker) in enumerate(SHOW):
                y=i+.188*(j-1.5)
                v,l,h=stats[axis if a else "none",a,rule]
                if np.isfinite(v):
                    ax.plot([l,h],[y,y],lw=1.55,color=color)
                    ax.plot(v,y,marker=marker,ms=4.9,color=color,clip_on=False)
                else:
                    ax.text(.95,y,"Unavailable",transform=ax.get_yaxis_transform(),ha="right",color=color,va="center",size=7.0)
    axes[0].set_ylabel("Background amplitude",labelpad=9)
    fig.text(.033,.073,"All rules use one noisy point reading per period. Values average the three rotations of one drive. Both panels repeat the same unperturbed run.",
             fontsize=9.0)
    fig.text(.033,.032,"Intervals resample 32 matched measurement histories only. Side 128, cutoff 42, 80 RK4 steps per period. The archive reports all seven rules.",
             fontsize=8.9,color=GRAY)
    save(fig,out,"shear")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path,default=ROOT/"results/wave10_figures")
    args=p.parse_args()
    draw(args.results,args.out)
