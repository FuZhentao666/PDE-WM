"""Marginal savings, realized gains and common reversals for the matched subset."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.plot_wave10_step import INK,GRAY,STROKE,rows,save,style
from scripts.plot_wave10_veto import STYLE,SCHEMES
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ARMS=[p+"_"+m for p in ("contrast","oracle") for m in ("local","half","full","continuation")]
LABELS=[p+"  /  "+m for p in ("C","Full field") for m in ("local","half","full","lookahead")]


def extract(folder):
    data={}
    for k,fields in (("policy",("gain",)),("stage",("instant_pp",)),("agreement",("reversal","missing"))):
        for row in rows(folder/(k+".csv")):
            if row["metric"] not in fields or row["horizon"]!="500" or row["arm"] not in ARMS:
                continue
            key=row["env"],row["arm"],row.get("scheme","all"),row["metric"]
            if key in data or int(row["blocks"])!=32:
                raise ValueError("Repeated or incomplete block estimates")
            v=[row[p] for p in ("mean","ci_low","ci_high")]
            if int(row["missing_blocks"]):
                if any(v) or k=="agreement":
                    raise ValueError("Unavailable means must stay unavailable")
                data[key]=None
            else:
                x,lo,hi=map(float,v)
                if not np.isfinite([x,lo,hi]).all() or lo>hi:
                    raise ValueError("Invalid estimates")
                data[key]=x,lo,hi
    if len(data)!=128:
        raise ValueError("Missing solver, method or comparison")
    return data


def draw(results,out):
    style()
    data=extract(results/"wave10_archive/margin")
    fig,axes=plt.subplots(2,3,figsize=(12.5,9.1),gridspec_kw={"width_ratios":[1,1,1.07]})
    fig.subplots_adjust(left=.162,right=.972,bottom=.152,top=.811,wspace=.238,hspace=.44)
    fig.text(.032,.939,"How much can a stricter local margin prevent?",weight="bold",size=17)
    fig.text(.033,.900,"Each proposal is tested at five amplitudes. The same 512 starts per flow are used across all three solvers.",
             color=GRAY,size=10)
    legend=[Line2D([],[],lw=1.4,color=c,marker=m,markersize=4.5,label=l)
            for (c,m),l in zip(STYLE,("64 grid","128 grid","128 grid, half step"))]
    legend.append(Line2D([],[],color=INK,marker="o",markersize=4.5,lw=1.4,label="Same start on every solver"))
    fig.legend(handles=legend,ncol=4,frameon=False,bbox_to_anchor=(.026,.887),loc="upper left",fontsize=9.5)
    for i,(env,label) in enumerate((("jets","Jets"),("turb","Turb"))):
        for col,ax in enumerate(axes[i]):
            ax.set_ylim(7.55,-.55)
            ax.set_yticks(range(8),LABELS if col==0 else [""]*8)
            ax.tick_params(axis="y",length=0,pad=8)
            ax.grid(axis="x")
            ax.spines["left"].set_visible(False)
            ax.axhline(3.5,color=STROKE,lw=1.)
            title=("Local savings","Gain at 500","Reversal on all solvers")[col]
            ax.set_title(f"{'ABCDEF'[3*i+col]}    {label}   /   {title}",loc="left",pad=10)
            if col<2:
                ax.axvline(0,color=INK,lw=.85)
                ax.set_xlabel("% of untreated trajectory cost",labelpad=6)
                ax.locator_params(axis="x",nbins=5)
                for j,name in enumerate(ARMS):
                    for t,(scheme,(color,mark)) in enumerate(zip(SCHEMES,STYLE)):
                        y=j+(t-1)*.24
                        value=data[env,name,scheme,("instant_pp","gain")[col]]
                        if value is None:
                            ax.text(.09+.12*t,y,"NA",color=color,va="center",ha="center",
                                    transform=ax.get_yaxis_transform(),fontsize=7)
                        else:
                            x,lo,hi=value
                            ax.plot([lo,hi],[y,y],lw=1.5,color=color)
                            ax.scatter(x,y,marker=mark,s=16,color=color,zorder=3)
                ax.margins(x=.076)
            else:
                ax.set_xlim(-3,119)
                ax.set_xticks([0,25,50,75,100])
                ax.set_xlabel("% of assigned starts",labelpad=6)
                for j,name in enumerate(ARMS):
                    x,lo,hi=[100*v for v in data[env,name,"all","reversal"]]
                    missing=data[env,name,"all","missing"][0]
                    if not 0<=x<=100 or not 0<=lo<=hi<=100 or not 0<=missing<=16:
                        raise ValueError("Invalid event data")
                    ax.plot([lo,hi],[j,j],lw=1.5,color=INK)
                    ax.scatter(x,j,s=17,color=INK,zorder=3)
                    ax.text(118,j,f"{x:.1f}"+("*" if missing else ""),ha="right",va="center",size=8)
    fig.text(.033,.071,"Local, half and full apply margins of 0, 0.5 and 1. Lookahead uses the full margin and the next true load. All four use privileged simulations.",
             color=GRAY,size=9)
    fig.text(.033,.044,"A reversal pairs positive local savings with a net loss. Bars show pointwise 95% intervals over 32 blocks. An asterisk flags incomplete comparisons.",
             color=GRAY,size=9)
    save(fig,out,"margin")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--out",type=Path,default=ROOT/"results/wave10_figures")
    args=parser.parse_args()
    draw(args.results,args.out)
