"""Conditional Brier risk as one reveals future forcing on a fixed history."""
import csv
import argparse
from pathlib import Path
import numpy as np


def read(root):
    with (root/"reveal_risk.csv").open(encoding="utf-8") as f:
        rows={r["arm"]:r for r in csv.DictReader(f)}
    if len(rows)!=10:
        raise ValueError("information sets")
    table={}
    for key,r in rows.items():
        p,q,n=map(int,(r["yes"],r["no"],r["n"]))
        if n!=2048 or n-p-q!=int(r["unresolved"]) or int(r["stops"]):
            raise ValueError("missing group or unexpected scope")
        # Place the descriptive marker at the center of the identified sample range.
        if key=="fresh":
            y0,y1=p/n,1-q/n
            center=(y0*(1-y0)+y1*(1-y1))/2
        else:
            center=(1+(p-q)/n)/4
        lo,hi=float(r["brier_lo"]),float(r["brier_hi"])
        if not (0<=lo<=center<=hi<=.25):
            raise ValueError("risk interval")
        table[key]=(lo,center,hi)
    return table


def draw(root):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    d=read(root)
    ink="#182737"
    text="#415368"
    grid="#dfe5eb"
    primary="#135d9d"
    secondary="#007164"
    orange="#aa501e"
    mpl.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"font.size":8.2,
                         "axes.labelsize":8.2,"xtick.labelsize":7.8,"ytick.labelsize":7.6})
    fig,(a,b)=plt.subplots(1,2,figsize=(7.12,2.36),gridspec_kw={"width_ratios":[1.,1.02]})
    fig.subplots_adjust(left=.079,right=.98,wspace=.55,top=.82,bottom=.212)
    for ax,title in ((a,"A   Reveal the drive up to a date"),(b,"B   Reveal components through 100")):
        ax.set_title(title,loc="left",fontsize=8.9,color=ink,weight="bold",pad=10)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a9b8c6")
        ax.spines["bottom"].set_linewidth(.6)
        ax.tick_params(length=0,labelcolor=text,pad=3)
        ax.xaxis.label.set_color(text)
        ax.grid(axis="y" if ax is a else "x",color=grid,lw=.65)
        ax.set_axisbelow(True)
    t=[50,60,70,80,90,100]
    lo,mid,hi=np.array([d[k] for k in ("fresh","t60","t70","t80","t90")]+[(0,0,0)]).T
    a.plot(t,mid,color=primary,lw=1.25,alpha=.68,zorder=2)
    a.errorbar(t,mid,yerr=[mid-lo,hi-mid],fmt="o",ms=4.25,lw=1.45,color=primary,capsize=3,
               capthick=1.1,zorder=4)
    a.set_xticks(t)
    a.set_yticks([0,.05,.1,.15,.20],["0",".05",".10",".15",".20"])
    a.set_xlim(47.5,102.5)
    a.set_ylim(-.008,.22)
    a.set_ylabel("Best Brier score",color=text)
    a.set_xlabel("Last known period",labelpad=4)
    a.text(76,.18,"Pulse at 50",fontsize=8.0,color=ink,weight="bold")
    a.text(76,.156,"Cost through 100",fontsize=7.75,color=text)
    groups=("fresh","S","SA","SP","SAX","SAY")
    labels=("Current only","Dates","Dates + amp.","Dates + phases","Dates + amp. + x","Dates + amp. + y")
    yy=[5.5,4.5,3.25,2.25,1,0]
    for k,y,col in zip(groups,yy,(primary,primary,orange,secondary,orange,secondary)):
        x,m,z=d[k]
        b.errorbar(m,y,xerr=[[m-x],[z-m]],fmt="o",c=col,lw=1.6,capsize=3,capthick=1.1,ms=4.3)
    b.axhspan(1.73,3.78,color="#f1f4f7",zorder=-2)
    b.set_yticks(yy,labels)
    b.set_ylim(-.53,6.05)
    b.set_xlim(-.002,.22)
    b.set_xticks([0,.05,.10,.15,.20],["0",".05",".10",".15",".20"])
    b.set_xlabel("Best Brier score",labelpad=4)
    return fig


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    fig=draw(args.root)
    args.out.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.out/"reveal.png",dpi=220)
    fig.savefig(args.out/"reveal.pdf",metadata={"Author":None,"CreationDate":None,"Creator":None,
                 "ModDate":None,"Producer":None})
