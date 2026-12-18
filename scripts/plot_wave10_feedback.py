"""Plot development fingerprints and the two prespecified return-path panels."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.plot_wave10_step import INK,TEAL,BLUE,RED,GRAY,OCHRE,STROKE,rows,save,style
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

FLOWS = ("jets","turb")
NAMES = {"jets":"Jets","turb":"Turb"}
METHOD = {"nominal":"W","supervised":"E"}
PAL = {"jets":BLUE,"turb":OCHRE}
TAGS = ("g80","low_out_high_return","high_out_low_return","g120","lead","perp")
ROW = ("0.8     0.8","0.8     1.2","1.2     0.8","1.2     1.2","Leading","Perp.")
CMAP=LinearSegmentedColormap.from_list("excess",["#EFF4F7","#F2CE9D","#DB7D47","#922F3C"])


def lead(fig,title,sub):
    fig.text(.065,.945,title,size=15,weight="bold")
    fig.text(.065,.898,sub,size=10,color=GRAY)


def title(ax,text):
    ax.set_title(text,loc="left",pad=12,fontsize=10.5)


def draw_matrix(ax,data,n=128):
    y=np.asarray(data)
    if y.shape!=(6,8) or not ((y>=0)&(y<=n)).all():
        raise ValueError("Invalid stress panel")
    ax.imshow(y/n,cmap=CMAP,vmin=0,vmax=1,aspect="auto",interpolation="none")
    for i in range(len(y)):
        for j,v in enumerate(y[i]):
            s=f"{v:.0f}" if n==128 else f"{100*v/n:.1f}"
            ax.text(j,i,s,ha="center",va="center",size=8.1,
                    color="white" if v/n>.62 else INK,weight="bold" if v/n>.85 else "normal")
    ax.set_xticks(range(8),["W","E"]*4,fontsize=8)
    ax.set_yticks(range(6),ROW,fontsize=8.4)
    ax.tick_params(length=0,pad=5)
    for i in range(7):
        ax.axvline(i+.5,lw=4 if i==3 else (1.7 if i%2==1 else .55),color="white")
    for j in range(5):
        ax.axhline(j+.5,lw=3 if j==3 else .55,color="white")
    for i,label in enumerate(("Jets","Turb","Jets","Turb")):
        ax.text((i+.5)/4,1.03,label,ha="center",va="bottom",size=9,transform=ax.transAxes)
    for j,v in enumerate(("Half step","Quarter step")):
        ax.text((j+.5)/2,-.16,v,ha="center",va="top",size=9.2,weight="bold",transform=ax.transAxes)
    ax.text(-.014,1.03,"o         r",ha="right",va="bottom",size=8.4,color=GRAY,transform=ax.transAxes)
    for sp in ax.spines.values():
        sp.set_visible(False)


def development(results,out):
    items=rows(results/"wave10_archive/poles/timing.csv")
    table={(a["environment"],METHOD[a["method"]],int(a["refine"]),a["arm"]):a for a in items}
    if len(items)!=len(table) or len(table)!=176 or {a["n"] for a in items}!={"128"}:
        raise ValueError("Expected all development records")
    style()
    fig=plt.figure(figsize=(11.8,6.5))
    lead(fig,"Feedback direction changes the frequency of excessive growth",
         "Development runs   /   Fixed training data   /   128 starts per flow observed under every intervention")
    a=fig.add_axes([.077,.257,.33,.49])
    b=fig.add_axes([.545,.295,.419,.434])
    title(a,"A    Growth witnesses across gains")
    fig.text(.475,.774,"B    Crossed feedback and direction controls",size=10.5,weight="bold")
    gain=[.9,.95,.99,1,1.01,1.05,1.1,1.2,1.3]
    a.axvline(1.,color=GRAY,ls=(0,(3,2)),lw=1)
    a.grid(axis="y")
    for env in FLOWS:
        for r in (2,4):
            for kind,marker in (("W","o"),("E","s")):
                v=[int(table[env,kind,r,"g"+str(round(100*g))]["first_excess_n"])/128 for g in gain]
                a.plot(gain,v,lw=1.4,ms=4,ls="-" if r==2 else "--",marker=marker,
                       color=PAL[env],mfc="white" if r==4 else PAL[env],markeredgewidth=1.05)
    a.set_xlim(.88,1.32)
    a.set_xticks([.9,1,1.1,1.2,1.3])
    a.set_ylim(-.04,1.065)
    a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    a.set_ylabel("Paths with at least one finite excess")
    a.set_xlabel(r"Output and feedback gain  $g/g_*$")
    a.text(.97,.56,"Unit root",rotation=90,ha="center",size=9,color=GRAY)
    handles=[Line2D([],[],color=PAL[k],lw=2,label=NAMES[k]) for k in FLOWS]
    handles+=[Line2D([],[],color=INK,ls=ls,lw=1.35,label=s) for ls,s in (("-","Half step"),("--","Quarter step"))]
    handles+=[Line2D([],[],color=INK,ls="",marker=m,ms=4,label=s) for m,s in (("o","W"),("s","E"))]
    fig.legend(handles=handles,ncol=3,frameon=False,fontsize=8.6,loc="lower center",
               bbox_to_anchor=(.26,.083),columnspacing=2.1)
    layout=[(e,m,r) for r in (2,4) for e in FLOWS for m in ("W","E")]
    data=[[int(table[e,m,r,k]["first_excess_n"]) for e,m,r in layout] for k in TAGS]
    draw_matrix(b,data)
    fig.text(.51,.157,"Cells count affected paths out of 128. The first four rows vary",fontsize=8.8)
    fig.text(.51,.124,"output o and feedback r. The last two contract one direction",fontsize=8.8)
    fig.text(.51,.091,"at the same high output and equal matrix perturbation norm.",fontsize=8.8)
    fig.text(.065,.038,"W uses nominal moments. E uses supervised increments. Each witness is a finite violation of the input-based growth bound.",
             fontsize=8.7,color=GRAY)
    save(fig,out,"feedback_development")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path,default=ROOT/"results/wave10_figures")
    args=p.parse_args()
    development(args.results,args.out)
