"""Independent actuator translations and all predeclared moment comparisons."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.plot_wave10_step import INK, BLUE, TEAL, OCHRE, GRAY, RED, STROKE, rows, save, style
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

COLUMNS = ("jets","turb")
TITLES = ("Jets","Turb")
NAMES = ("Aligned beats crossed","Fixed-response crossover","Period and sign",
         "Negated action replay","Causal 2–3 boundary","Lagged 2–3 boundary","Lagged quarter period",
         "Wiener beats zero","Wiener beats supervised","Vs. rescaled supervised","Rescaled Wiener wins",
         "Vs. 1.5 × supervised","Vs. diagonal covariance","Vs. isotropic covariance","Vs. raw sensor moment",
         "Matched effort")


def inputs(results):
    path = results/"wave10_archive/phase"
    scores = {(r["environment"],int(r["event"])):r for r in rows(path/"sign_tests.csv")}
    require = lambda r: int(r["n"])==32 and (int(r["wins"])>=25)==bool(int(r["passes"]))
    if len(scores)!=32 or not all(map(require,scores.values())):
        raise ValueError("Invalid decision family")
    gains = {}
    for r in rows(path/"independent_policy.csv"):
        if r["kind"]=="parity" and r["horizon"]=="500" and r["metric"]=="gain":
            key = r["environment"],int(r["jet"]),r["arm"]
            if key in gains or r["blocks"]!="32":
                raise ValueError("Invalid parity grid")
            gains[key] = r
    if len(gains)!=72:
        raise ValueError("Incomplete parity table")
    return scores,gains


def draw(results,out):
    style()
    tests,gains = inputs(results)
    fig = plt.figure(figsize=(13.3,8.7))
    grid = fig.add_gridspec(2,2,width_ratios=[1.65,.77],left=.086,right=.958,bottom=.155,
                            top=.82,hspace=.53,wspace=.78)
    fig.text(.037,.939,"What survives a change in actuator position?",fontsize=17,weight="bold")
    fig.text(.038,.892,"Independent physical inputs    /    32 blocks × 256 starts per flow    /    One frozen training source    /    Half-step solver, H500",
             size=10.4,color=GRAY)
    for i,(key,env) in enumerate(zip(COLUMNS,TITLES)):
        ax = fig.add_subplot(grid[i,0])
        ax.set_title(f"{'AB'[i]}    {env}    ·    Physical gain by relative displacement",loc="left",pad=11)
        ax.grid(axis="y")
        ax.axhline(0,color=INK,lw=.85)
        ax.set_ylabel("Mean gain (%)")
        ax.set_xticks(range(6),("Aligned","+2","+3","+8","+16","+8, sign\ncorrected"))
        for j,color,sym,dx in ((0,BLUE,"o",-.10),(4,OCHRE,"s",.10)):
            for l,n in enumerate([f"g{j+d}" for d in (0,2,3,8,16)]+["corrected_pi"]):
                rec = gains[key,j,n]
                if not rec["mean"]:
                    ax.text(l+dx,0.,"NA",rotation=90,color=color,ha="center",va="bottom",size=8)
                    continue
                mean,lo,hi = (float(rec[x]) for x in ("mean","ci_low","ci_high"))
                ax.vlines(l+dx,lo,hi,lw=2,color=color,zorder=2)
                ax.scatter(l+dx,mean,color=color,s=30,marker=sym,zorder=3,lw=.5,ec="white")
        ax.set_xlim(-.5,5.5)
        ax.margins(y=.17)
        if not i:
            handles = [Line2D([],[],color=c,marker=m,lw=0,label=f"Actuator shift {j}") for j,c,m in ((0,BLUE,"o"),(4,OCHRE,"s"))]
            fig.legend(handles=handles,frameon=False,ncol=2,loc="lower left",bbox_to_anchor=(.078,.082),fontsize=9.2)
    ax = fig.add_subplot(grid[:,1])
    ax.set_title("C    Joint wins out of 32",loc="center",pad=13)
    table = np.array([[int(tests[e,j]["wins"]) for e in COLUMNS] for j in range(1,17)])
    ax.set_xlim(-.5,1.5)
    ax.set_ylim(15.5,-.5)
    ax.set_yticks(range(16),NAMES)
    ax.set_xticks(range(2),TITLES)
    ax.xaxis.tick_top()
    ax.tick_params(axis="both",length=0,pad=7)
    for side in ax.spines.values():
        side.set_visible(False)
    for j,i in np.ndindex(table.shape):
        value = table[j,i]
        color = TEAL if value>=25 else ("#D9E8EE" if value>=16 else "#EEF2F5")
        ax.add_patch(plt.Rectangle((i-.49,j-.47),.98,.94,facecolor=color,lw=0))
        ax.text(i,j,str(value),ha="center",va="center",weight="bold" if value>=25 else "normal",
                color="white" if value>=25 else INK)
    ax.axhline(6.5,lw=1.1,color=INK)
    fig.text(.038,.055,"A and B show paired physical inputs with pointwise 95% block intervals. The +8 shift is half a spatial period and +16 repeats the same phase.",color=GRAY,size=9.1)
    fig.text(.038,.026,"C counts strict, alarm-free block events. Teal marks ≥25 wins after adjustment for 32 tests. The seven geometry events require both actuator positions.",color=GRAY,size=9.1)
    save(fig,out,"phase_independent")


def dose(results,out):
    """All effort controls are paired within the moments panel."""
    style()
    path = results/"wave10_archive/phase"
    effects = {(r["environment"],r["left"],r["right"]):r for r in rows(path/"independent_paired.csv")
               if r["kind"]=="moments" and r["metric"]=="gain_pp" and r["horizon"]=="500"}
    effort = {(r["environment"],r["arm"]):float(r["mean"]) for r in rows(path/"independent_policy.csv")
              if r["kind"]=="moments" and r["metric"]=="effort" and r["horizon"]=="500"}
    pairs = (("nominal","supervised"),("nominal","match_supervised"),("match_nominal","supervised"),
             ("nominal","threehalf_supervised"),("yoke_nominal","yoke_supervised"))
    names = ("Original filters","Rescale supervised","Rescale Wiener","1.5 × supervised","Match each step")
    fig,axes = plt.subplots(1,2,figsize=(11.85,5.9),gridspec_kw={"width_ratios":[1.23,1.]})
    fig.subplots_adjust(top=.731,bottom=.256,left=.177,right=.962,wspace=.34)
    fig.text(.038,.921,"How much of the gain comes from action magnitude?",size=16.3,weight="bold")
    fig.text(.039,.856,"Independent physical inputs    /    32 paired blocks per flow    /    500 decisions    /    Wiener and supervised load filters",size=10.2,color=GRAY)
    a,b = axes
    for i,(ax,title,xlabel,base) in enumerate(zip(axes,
            ("A    Gain difference","B    Cumulative action cost"),
            ("Wiener minus supervised (percentage points)","Wiener / supervised (ratio)"),(0.,1.))):
        ax.set_title(title,loc="left",pad=14)
        ax.set_xlabel(xlabel,labelpad=8)
        ax.set_ylim(4.57,-.57)
        ax.set_yticks(range(5),names if i==0 else [""]*5)
        ax.tick_params(axis="y",length=0,pad=8)
        ax.spines["left"].set_visible(False)
        ax.axvline(base,color=INK,lw=.9,zorder=2)
        ax.axhspan(3.54,4.53,color="#EBF2F6",zorder=-1,lw=0)
        ax.grid(axis="x",lw=.6)
    for e,name,color,dy,mark in zip(COLUMNS,TITLES,(BLUE,OCHRE),(-.145,.145),("o","s")):
        for j,(w,s) in enumerate(pairs):
            pos = j+dy
            rec = effects[e,w,s]
            v,lo,hi = [float(rec[k]) for k in ("mean","ci_low","ci_high")]
            ratio = effort[e,w]/effort[e,s]
            if j==4 and abs(ratio-1.)>1.e-5:
                raise ValueError("Different effort in the coupled comparison")
            a.plot([lo,hi],[pos,pos],color=color,lw=2.3,solid_capstyle="round")
            a.scatter(v,pos,color=color,marker=mark,s=27,lw=.55,ec="white",zorder=4)
            a.text(hi+.145 if v>=0 else lo-.145,pos,f"{v:+.2f}",va="center",ha="left" if v>=0 else "right",color=color,fontsize=8)
            b.plot([1.,ratio],[pos,pos],lw=2.2,alpha=.6,color=color)
            b.scatter(ratio,pos,color=color,marker=mark,s=27,lw=.55,ec="white",zorder=4)
            b.text(ratio+.038 if ratio>=.995 else ratio-.038,pos,f"{ratio:.2f}",va="center",ha="left" if ratio>=.995 else "right",color=color,fontsize=8)
    a.set_xlim(-5.25,4.3)
    b.set_xlim(.20,2.27)
    handles = [Line2D([],[],color=c,marker=m,lw=0,label=k) for k,c,m in zip(TITLES,(BLUE,OCHRE),("o","s"))]
    fig.legend(handles=handles,frameon=False,ncol=2,loc="upper right",bbox_to_anchor=(.566,.803),fontsize=9.2)
    fig.text(.039,.091,"A shows pointwise 95% intervals over whole blocks. B compares mean realized action costs. Rescaling matches training RMS before clipping.",color=GRAY,size=8.9)
    fig.text(.039,.045,"The shaded comparison reduces both commands to the smaller norm at every decision. It uses both trajectories and is a privileged diagnostic.",color=GRAY,size=8.9)
    save(fig,out,"phase_effort")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path,default=ROOT/"results/wave10_figures")
    args = p.parse_args()
    draw(args.results,args.out)
    dose(args.results,args.out)
