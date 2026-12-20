"""Compare within-prefix sign counts with original-drive numerical drift."""
import argparse
import csv
from pathlib import Path
import numpy as np

if __package__:
    from . import risk_futures as futures
else:
    import risk_futures as futures


def collect(root):
    m, a = futures.read(root)
    def lookup(name):
        with (root/"development"/("future_"+name+".csv")).open(encoding="utf8") as f:
            return {(r["env"],r["task"]):r for r in csv.DictReader(f)
                    if r["h"]=="500" and r.get("level","all")=="all"}
    summary, replay = lookup("floors"), lookup("replay")
    task = np.array([r["config"]["env"] for r in m["jobs"]])
    counts, comparison = {}, {}
    for env in ("turb","jets"):
        for role in ("pulse","path"):
            key = env, role
            q = summary[key]
            positive = a[role+"_event"][task==env,-1,1:]
            if positive.shape!=(96,32) or not np.isin(positive,[0,1]).all():
                raise ValueError("change the display for invalid or unassigned data")
            z = positive.sum(1).astype(int)
            if z.sum()!=int(q["positives"]) or ((z>0)&(z<32)).sum()!=int(q["mixed"]):
                raise ValueError("sign count")
            old = a["prior_"+role][task==env,-1]
            new = a[role][task==env,-1,0]
            if not np.isfinite(old+new).all() or np.count_nonzero((old>0)!=(new>0)) != int(replay[key]["mismatch"]):
                raise ValueError("original continuation")
            counts[key] = np.bincount(z,minlength=33).cumsum()
            comparison[key] = old,new
    return counts,comparison


def draw(root):
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,"axes.axisbelow":True})
    counts, replay = collect(root)
    ink, gray, pale = "#17283a","#42586b","#dbe4eb"
    blue, red = "#1465a3","#a64617"
    fig,axes = plt.subplots(1,3,figsize=(7.18,2.34),gridspec_kw={"width_ratios":[1.,1.,1.07]})
    fig.subplots_adjust(left=.082,right=.989,wspace=.38,top=.79,bottom=.24)
    for ax,title in zip(axes,("A   Turb","B   Jets","C   Turb, original drive"),strict=True):
        ax.set_title(title,loc="left",pad=14,color=ink,weight="bold",size=8.7)
        ax.tick_params(length=0,pad=3,labelsize=7.25,colors=gray)
        for edge in ax.spines.values():
            edge.set_visible(False)
        ax.grid(axis="y",color=pale,lw=.65)
    for ax,env in zip(axes[:2],("turb","jets"),strict=True):
        ax.set(xlim=(-.6,32.6),ylim=(-1,99),yticks=[0,24,48,72,96],xticks=[0,8,16,24,32])
        ax.set_xlabel("Losses in 32 futures",labelpad=4,color=ink)
        for key,style,color in (("path","--",red),("pulse","-",blue)):
            y=counts[env,key]
            ax.step(np.arange(-1,34),np.r_[0,y,y[-1]],where="post",ls=style,color=color,lw=1.46)
    axes[0].set_ylabel("Histories at or below count",color=ink,labelpad=6)
    axes[0].text(3,55,"Pulse",color=blue,weight="bold")
    axes[0].text(18.5,23,"Veto",color=red,weight="bold")
    axes[1].text(3,79,"Veto",color=red,weight="bold")
    axes[1].text(17,50,"Pulse",color=blue,weight="bold")
    a=axes[-1]
    old,new=replay["turb","pulse"]
    changed=(old>0)!=(new>0)
    x,y=old/1000,new/1000
    lo,hi=-1.86,2.66
    if np.min([x,y])<lo or np.max([x,y])>hi:
        raise ValueError("axis would omit points")
    a.set(xlim=(lo,hi),ylim=(lo,hi),xticks=[-1,0,1,2],yticks=[-1,0,1,2])
    a.plot([lo,hi],[lo,hi],ls=":",color=gray,lw=.8)
    a.axvline(0,color=gray,lw=.62)
    a.axhline(0,color=gray,lw=.62)
    a.scatter(x[~changed],y[~changed],s=9,facecolors="none",edgecolors=blue,lw=.67,zorder=4)
    a.scatter(x[changed],y[changed],s=13,marker="x",c=red,lw=.93,zorder=5)
    a.set_xlabel("GPU pulse excess / 1,000",color=ink,labelpad=4)
    a.set_ylabel("CPU pulse excess / 1,000",color=ink,labelpad=2)
    a.text(lo+.07,hi-.12,f"{changed.sum()} flips",va="top",color=red,weight="bold",size=7.35)
    return fig


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    fig=draw(args.root)
    args.out.mkdir(exist_ok=True,parents=True)
    fig.savefig(args.out/"future-counts.png",dpi=220)
    fig.savefig(args.out/"future-counts.pdf",metadata=dict.fromkeys(("CreationDate","ModDate","Creator","Producer")))
