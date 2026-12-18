"""Compare cumulative and late-window physical costs at the original time grid."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.plot_wave10_step import BLUE, TEAL, GRAY, STROKE, OCHRE, INK, rows, save, style
import matplotlib.pyplot as plt
import numpy as np

ARMS = ("interpolate","fourier","fir","state","contrast","direct","lqr","tracking")
LABELS = ("Interpolation","Fourier","FIR","State","Contrast","Direct","LQR","Tracking LQR")
H = (20,50,100,200,500)


def draw(results,out,split="development"):
    style()
    folder = results/"wave10_archive/ks_analytic"
    dev = split=="development"
    n = 2 if dev else 32
    def table(name,key):
        result = {}
        for r in rows(folder/(name+".csv")):
            if r["split"]==split:
                index = key(r)
                if index in result or int(r["blocks"])!=n:
                    raise ValueError("Incorrect population")
                result[index] = r
        return result
    policy = table("policy",lambda r:(r["arm"],r["metric"],int(r["horizon"])))
    late = table("windows",lambda r:(r["arm"],r["metric"],int(r["start"])))
    gap = table("paired",lambda r:(r["first"],r["second"],r["metric"],int(r["horizon"])))
    def triple(row):
        return [float(row[k]) for k in ("mean","ci_low","ci_high")]
    fig,axes = plt.subplots(1,3,figsize=(13.8,5.9),gridspec_kw={"width_ratios":[1.,1.,1.25]})
    fig.subplots_adjust(top=.723,bottom=.258,left=.114,right=.964,wspace=.45)
    fig.text(.036,.918,"Early and sustained control on stationary KS",size=17,weight="bold")
    sample = "Development    /    2 datasets × 64 starts" if dev else "Independent inputs    /    32 datasets × 256 starts"
    fig.text(.037,.852,sample+"    /    Same eight sensors, noise and action limit    /    Analytic policies use known physical operators",
             color=GRAY,size=10.1)
    a,b,c = axes
    for ax,name in zip(axes,("A    Cost at H500","B    Cost per step after H200","C    Savings over direct feedback")):
        ax.set_title(name,loc="left",pad=17)
    for i,ax in enumerate((a,b)):
        ax.set_yticks(range(8),LABELS if i==0 else [""]*8)
        ax.set_ylim(7.61,-.61)
        ax.tick_params(axis="y",length=0,pad=8)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
        for j,key in enumerate(ARMS):
            col = OCHRE if key=="direct" else TEAL if key=="tracking" else BLUE
            value,lo,hi = triple(policy[key,"cost",500] if not i else late[key,"cost",200])
            ax.barh(j,value,height=.51,color=col,alpha=.83,zorder=2)
            ax.plot((lo,hi),(j,j),color=INK,lw=1.25,zorder=4)
            ax.text(hi+(.65 if not i else .00065),j,f"{value:.2f}" if not i else f"{value:.4f}",
                    color=INK,size=8.6,va="center")
        ax.set_xlim(0.,max(triple(policy[key,"cost",500] if not i else late[key,"cost",200])[2] for key in ARMS)*1.29)
        ax.locator_params(axis="x",nbins=5)
        ax.set_xlabel("Cumulative physical cost" if not i else "Mean physical cost",labelpad=9)
    c.axhline(0,color=INK,lw=.9)
    c.grid(axis="y")
    for key,color,label,mark in (("tracking",TEAL,"Tracking LQR","D"),("lqr",BLUE,"LQR","o")):
        v,lo,hi = np.array([triple(gap[key,"direct","savings",h]) for h in H]).T
        c.plot(H,v,marker=mark,lw=1.8,ms=4.8,color=color,label=label)
        c.vlines(H,lo,hi,lw=1.25,color=color)
    c.set_xticks([20,100,200,350,500])
    c.set_xlim(0,525)
    c.set_xlabel("Cumulative horizon",labelpad=9)
    c.set_ylabel("Direct cost minus analytic cost")
    c.legend(loc="upper left",frameon=False,fontsize=8.5)
    c.margins(y=.19)
    refs = [triple(policy[k,"gain",500])[0] for k in ("static","shuffled","fourier")]
    fig.text(.037,.10,f"Mean gain at H500    /    Static cancellation   {refs[0]:.2f}%       Shuffled Fourier actions   {refs[1]:.2f}%       Fourier feedback   {refs[2]:.2f}%.    "
             +"Panels A and B show active feedback only.",color=GRAY,size=9)
    explanation = ("Intervals span the two dataset means. Neural results average three matched labels." if dev else
                   "Intervals use 20,000 paired resamples of 32 independent datasets, with one learned fit per dataset.")
    fig.text(.037,.051,explanation+" The tracking offset assumes known forcing. Points show recorded horizons.",color=GRAY,size=9)
    save(fig,out,"ks_analytic_"+split)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path,default=ROOT/"results/wave10_figures")
    p.add_argument("--development-only",action="store_true")
    args = p.parse_args()
    draw(args.results,args.out)
    if not args.development_only:
        draw(args.results,args.out,"independent")
