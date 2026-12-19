"""Compare local and realized gains at H500 and the same-start reversal on all grids."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.plot_wave10_step import INK,BLUE,TEAL,OCHRE,GRAY,STROKE,rows,save,style
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

SCHEMES = ("low","wide","fine")
RULES = ("contrast","state","direct","fir","oracle")
ARMS = [p+q for p in RULES for q in ("","_veto")]
DISPLAY = ("C","S","D","FIR","Full field")
LABELS = [p+q for p in DISPLAY for q in (""," + veto")]
STYLE = ((BLUE,"o"),(OCHRE,"^"),(TEAL,"s"))


def extract(folder):
    values = {}
    for group,metrics in (("policy",("gain",)),("stage",("immediate_pp",)),
                          ("agreement",("strict_rate","reversal_rate","missing"))):
        for r in rows(folder/(group+".csv")):
            if r["metric"] not in metrics or r["horizon"]!="500" or r["arm"] not in ARMS:
                continue
            key = r["env"],r["arm"],r.get("scheme","all"),r["metric"]
            if key in values or int(r["blocks"])!=32:
                raise ValueError("Bad number of independent blocks")
            v = [r[k] for k in ("mean","ci_low","ci_high")]
            if int(r["missing_blocks"]):
                if any(v) or group=="agreement":
                    raise ValueError("Unconditional mean after missing trial")
                values[key] = None
            else:
                values[key] = tuple(map(float,v))
                if not np.isfinite(values[key]).all():
                    raise ValueError("Nonfinite chart value")
    if len(values)!=180:
        raise ValueError("Missing solver or policy")
    return values


def draw(results,out):
    style()
    data=extract(results/"wave10_archive/veto")
    fig,axes=plt.subplots(2,3,figsize=(12.7,10.8),gridspec_kw={"width_ratios":[1,1,1.08]})
    fig.subplots_adjust(left=.125,right=.968,bottom=.13,top=.808,wspace=.255,hspace=.36)
    fig.text(.035,.947,"When a one-period saving precedes a long-run loss",size=18,weight="bold")
    fig.text(.036,.914,"Each flow has 32 blocks of 64 starts. All policies act on their own histories for 500 decisions.",
             size=10,color=GRAY)
    handles=[Line2D([],[],lw=1.3,color=c,marker=m,markersize=4.5,label=l)
             for (c,m),l in zip(STYLE,("64 grid","128 grid","128 grid, half step"))]
    handles.extend([Line2D([],[],marker="o",lw=0,color=INK,mfc=c,label=l,markersize=5)
                    for c,l in (("white","Positive local sum, negative gain"),(INK,"Also no worse step"))])
    fig.legend(handles=handles,ncol=5,frameon=False,loc="upper left",bbox_to_anchor=(.029,.897),fontsize=9.4)
    for i,(e,label) in enumerate((("jets","Jets"),("turb","Turb"))):
        for col,ax in enumerate(axes[i]):
            ax.set_ylim(9.6,-.6)
            ax.set_yticks(range(10),LABELS if col==0 else [""]*10)
            ax.tick_params(axis="y",length=0,pad=9)
            ax.grid(axis="x")
            ax.spines["left"].set_visible(False)
            for sep in (1.5,3.5,5.5,7.5):
                ax.axhline(sep,color=STROKE,lw=.8)
            title=("Local savings","Gain over zero","Reversal on all three grids")[col]
            ax.set_title(f"{'ABCDEF'[3*i+col]}    {label}   /   {title}",pad=11,loc="left")
            if col<2:
                ax.set_xlabel("% of untreated trajectory cost",labelpad=6)
                ax.axvline(0,color=INK,lw=.85)
                for j,arm in enumerate(ARMS):
                    for t,(k,(color,marker)) in enumerate(zip(SCHEMES,STYLE)):
                        a=data[e,arm,k,("immediate_pp","gain")[col]]
                        y=j+.235*(t-1)
                        if a is None:
                            ax.text(.06+.12*t,y,"NA",color=color,va="center",ha="center",
                                    transform=ax.get_yaxis_transform(),fontsize=7)
                        else:
                            x,lo,hi=a
                            ax.plot([lo,hi],[y,y],color=color,lw=1.5)
                            ax.scatter([x],[y],marker=marker,color=color,s=17,zorder=3)
                ax.margins(x=.075)
                ax.locator_params(axis="x",nbins=6)
            else:
                ax.set_xlim(-3,118)
                ax.set_xticks([0,25,50,75,100])
                ax.set_xlabel("% of all assigned starts",labelpad=6)
                for j,arm in enumerate(ARMS):
                    x,y=[100*data[e,arm,"all",m][0] for m in ("strict_rate","reversal_rate")]
                    absent=data[e,arm,"all","missing"][0]
                    if not 0<=x<=y<=100 or not 0<=absent<=64:
                        raise ValueError("Impossible event fractions")
                    ax.plot([x,y],[j,j],color=GRAY,lw=1.2)
                    ax.scatter([y],[j],facecolor="white",edgecolor=INK,s=40,zorder=3)
                    ax.scatter([x],[j],color=INK,s=12,zorder=4)
                    txt=f"{x:.1f}"+("*" if absent else "")
                    ax.text(117,j,txt,ha="right",va="center",size=8,color=INK)
    fig.text(.036,.059,"The veto compares the proposed and zero commands at the same state using the true one-period cost. The full-field rule sees the current field.",
             size=9,color=GRAY)
    fig.text(.036,.034,"Bars are pointwise 95% block intervals. Numbers give the strict percentage. An asterisk marks incomplete comparisons counted as non-events.",
             size=9,color=GRAY)
    save(fig,out,"veto")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path,default=ROOT/"results/wave10_figures")
    a=p.parse_args()
    draw(a.results,a.out)
