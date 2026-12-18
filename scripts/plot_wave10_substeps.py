"""Original pH policy under a crossed arithmetic and time-step intervention."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.plot_wave10_step import INK,GRAY,TEAL,BLUE,OCHRE,STROKE,RED,rows,save,style
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ORDER = ("fixed32","fixed64","regular32","regular","strict32","strict")
TICKS = ("Fixed  ·  32","Fixed  ·  64","Adaptive  ·  32","Adaptive  ·  64","Stricter  ·  32","Stricter  ·  64")
LABELS = ("multi_jump","drift")
COLORS = (TEAL,OCHRE)


def source(results):
    root = results/"wave10_archive/substeps"
    items = rows(root/"groups.csv")
    table = {r["key"]:r for r in items}
    trajectories = rows(root/"by_run.csv")
    if len(table)!=len(items) or len(table)!=600 or len(trajectories)!=216:
        raise ValueError("Incomplete grid")
    cells = {}
    for e in ("jets","turb"):
        for r in ORDER:
            for s in LABELS:
                key = f"{e}/{s}/{r}/ph/500"
                vals = table[key]
                raw = [u for u in trajectories if (u["env"],u["rule"],u["schedule"],u["controller"])==(e,r,s,"ph")]
                if int(vals["n"])!=96 or sorted(int(v["seed"]) for v in raw)!=[42,43,44]:
                    raise ValueError(f"Unmatched seed labels for {key}")
                for x,y in (("invalid","nonfinite_rate"),("physical","physical_failure_rate")):
                    if sum(int(u[x]) for u in raw)!=round(96.*float(vals[y])):
                        raise ValueError("Contradictory alarm count")
                if bool(float(vals["nonfinite_rate"]))==bool(vals["mean_gain_pct"]):
                    raise ValueError("Unconditional mean coverage changed")
                cells[e,r,s] = vals
    return cells


def draw(results,out):
    style()
    grid = source(results)
    fig,axes = plt.subplots(2,2,figsize=(12.7,8.35))
    fig.subplots_adjust(left=.138,right=.967,top=.79,bottom=.171,wspace=.375,hspace=.42)
    fig.text(.041,.938,"Finite rollouts can still be costly",size=18,weight="bold")
    fig.text(.041,.89,"Original pH controller   /   500 periods   /   Only the plant integrator changes   /   3 training labels on 32 shared starts",size=10,color=GRAY)
    titles = ("A    Jets    ·    Nonfinite gain","B    Jets    ·    Physical alarm",
              "C    Jets    ·    Mean gain","D    Turb    ·    Mean gain")
    for i,ax in enumerate(axes.ravel()):
        ax.set_title(titles[i],loc="left",pad=10)
        ax.set_yticks(range(6),TICKS)
        ax.tick_params(axis="y",length=0,pad=7)
        ax.set_ylim(5.58,-.58)
        ax.grid(axis="x",lw=.55)
        for y in (1.5,3.5):
            ax.axhline(y,color=STROKE,lw=.85)
        ax.spines["left"].set_visible(False)
        if i<2:
            ax.set_xlim(-.05,1.14)
            ax.set_xticks(np.arange(5)/4,("0","25","50","75","100"))
            ax.set_xlabel("Affected runs (%)")
        else:
            ax.set_xlim((-2800.,120.) if i==2 else (-72.,4.))
            ax.axvline(0.,color=INK,lw=.8)
            ax.set_xlabel("Gain relative to matched zero control (%)")
        metric = ("nonfinite_rate","physical_failure_rate","mean_gain_pct","mean_gain_pct")[i]
        for l,r in enumerate(ORDER):
            for k,(s,color) in enumerate(zip(LABELS,COLORS)):
                cell = grid["turb" if i==3 else "jets",r,s]
                yy = l+(-.168 if k==0 else .168)
                if not cell[metric]:
                    if not k or i==3:
                        label = "Both unavailable" if i==2 else "Drift unavailable"
                        ax.text(-2630 if i==2 else -37,l if i==2 else yy,label,color=GRAY,fontsize=8,va="center")
                    continue
                x,lo,hi = (float(cell[metric+q]) for q in ("","_lo","_hi"))
                ax.plot([lo,hi],[yy,yy],lw=1.45,color=color,solid_capstyle="round")
                ax.scatter([x],[yy],s=28,marker="o" if not k else "D",color=color,
                           edgecolor="white",linewidth=.5,zorder=4)
                if i<2:
                    ax.annotate(str(round(x*96)),xy=(hi,yy),xytext=(8,0),textcoords="offset points",
                                fontsize=8.2,ha="left",va="center",color=color)
    icons = [Line2D([],[],lw=1.25,color=c,marker=m,ms=4.8,label=t) for c,m,t in
             zip(COLORS,("o","D"),("Multiple jumps","Drift"))]
    fig.legend(handles=icons,loc="lower left",bbox_to_anchor=(.029,.067),ncol=2,frameon=False)
    fig.text(.345,.09,"Labels in A and B are counts out of 96. Lines show pointwise 95% crossed bootstrap intervals.",fontsize=8.6,color=GRAY)
    fig.text(.04,.044,"32 and 64 denote plant arithmetic in bits. States return to float32 on the same physical decision clock. An invalid path withholds the mean.",
             fontsize=8.65,color=GRAY)
    save(fig,out,"substep_arithmetic")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=ROOT/"results")
    ap.add_argument("--out",type=Path,default=ROOT/"results/wave10_figures")
    args = ap.parse_args()
    draw(args.results,args.out)
