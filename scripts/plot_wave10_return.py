"""Plot the complete H500 feedback experiment, retaining unavailable comparisons."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.plot_wave10_step import INK,TEAL,BLUE,GRAY,OCHRE,STROKE,rows,save,style
from scripts.plot_wave10_feedback import CMAP
from scripts.build_wave10_evidence import require,read
from scripts.wave10_report_format import lookup
from scripts.wave10_report_followups import FEEDBACK,HEADS,FLOWS
import matplotlib.pyplot as plt
import numpy as np

TAGS=("g80","low_out_high_return","high_out_low_return","g120","g101","g105","lead","perp")
TESTS=("Output × feedback","Leading direction","Boundary gap","Positive W at 0.9 g∗",
       "Beats fixed W","Beats four E rules","Beats six load rules","Beats eight field rules")
SHORT={"base":"1","constant14":"1.4","onehalf":"1.5","g80":"0.8 g∗","g90":"0.9 g∗",
       "high_out_low_return":"out 1.2, return 0.8"}
PAIRS=tuple(k for k in HEADS if k!="W_g90")
TASK=("Jets","Turb")
COLOR=(BLUE,OCHRE)


def name(k):
    if k=="zero":
        return "Zero"
    head,suffix=k.split("_",1)
    if head in "WE":
        return head+"   "+SHORT[suffix]
    if head in "GL":
        return head+"   "+f"{int(suffix)/100:g}"
    return (head+("   full" if "history" in suffix else "   span"))+f"   {int(suffix[-2:])/100:g}"


def interval(row,field):
    p=[row[field+x] for x in ("","_lo","_hi")]
    if all(s=="" for s in p):
        return [np.nan]*3
    require(all(s!="" for s in p),"Partially missing interval")
    x=np.array(p,float)
    require(np.isfinite(x).all() and x[1]<=x[2],"Malformed interval")
    return x


def check(groups,effects,tests,votes):
    g=lookup(groups,"env stage h arm")
    d=lookup(effects,"env stage h arm other")
    t=lookup(tests,"env event")
    v=lookup(votes,"env train_ds")
    require((len(g),len(d),len(t),len(v))==(610,1180,16,64),"Missing feedback rows")
    require(all(r["starts"]=="8192" and r["batches"]=="32" for r in [*g.values(),*d.values()]),
            "Missing comparison blocks")
    counts=np.zeros((8,2),int)
    mat=np.empty((8,8))
    changes=np.empty((2,26,3))
    for j,e in enumerate(FLOWS):
        for i,(k,_) in enumerate(FEEDBACK):
            r=t[e,k]
            ballots=[int(v[e,str(511013+137*b)][k]) for b in range(32)]
            wins=sum(ballots)
            require(set(ballots)<={0,1} and int(r["n"])==32 and int(r["wins"])==wins and
                    int(r["index"])==i+1 and int(r["reject"])==(wins>=25) and
                    int(r["pooled_reject"])==(wins>=26),"Feedback test disagrees with ballots")
            counts[i,j]=wins
        for f,s in enumerate(("stress","refine")):
            for a,head in enumerate("WE"):
                for i,k in enumerate(TAGS):
                    y=interval(g[e,s,"500",head+"_"+k],"excess")
                    require(all(0<=x<=1 for x in y) and abs(8192*y[0]-round(8192*y[0]))<1.e-8,
                            "Invalid finite excess rate")
                    mat[i,4*f+2*j+a]=100*y[0]
        for i,k in enumerate(PAIRS):
            z=e,"utility","500"
            diff=d[(*z,"W_g90",k)]
            x=interval(diff,"gain")
            l,r=(interval(g[(*z,h)],"gain")[0] for h in ("W_g90",k))
            require(np.isclose(x[0],l-r,rtol=2.e-8,atol=1.e-9,equal_nan=True) and
                    (float(diff["missing"])>0)==np.isnan(x[0]),"Mismatched paired comparison")
            changes[j,i]=x
    return mat,counts,changes


def load(folder):
    require(read(folder/"manifest.json")["jobs"]==392,"Wait for the independent cohort")
    return check(*(rows(folder/(n+".csv")) for n in ("groups","effects","tests","events")))


def display(x):
    if 0<x<.05:
        return "<0.1"
    if 99.95<=x<100:
        return ">99.9"
    return f"{x:.1f}" if 0<x<100 else f"{x:.0f}"


def stress(mat,counts):
    style()
    fig=plt.figure(figsize=(12.25,5.6))
    a=fig.add_axes([.114,.205,.345,.465])
    b=fig.add_axes([.662,.205,.29,.465])
    fig.text(.026,.91,"How much does subtracting the previous command matter?",
             fontsize=15,weight="bold")
    fig.text(.026,.846,"Two switching flows    /    500 decisions   ·   32 refits and 8,192 starts per flow"
             "   ·   W uses nominal moments, E uses supervised increments",fontsize=9.75,color=GRAY)
    fig.text(.026,.754,"A   Starts with excess growth (%)",fontsize=11.3,weight="bold")
    fig.text(.525,.754,"B   Blocks satisfying each event",fontsize=11.3,weight="bold")
    a.imshow(mat,cmap=CMAP,vmin=0,vmax=100,aspect="auto",interpolation="none")
    for i in range(8):
        for j,z in enumerate(mat[i]):
            a.text(j,i,display(z),ha="center",va="center",color="white" if z>62 else INK,
                   weight="bold" if z>85 else "normal",size=8.45)
    a.set_xticks(range(8),["W","E"]*4)
    a.set_yticks(range(8),("0.8       0.8","0.8       1.2","1.2       0.8","1.2       1.2",
                           "1.01     1.01","1.05     1.05","Leading","Perpendicular"))
    a.text(-.016,1.037,"Out   Return",ha="right",transform=a.transAxes,fontsize=8.55,color=GRAY)
    for i,task in enumerate((*TASK,*TASK)):
        a.text((i+.5)/4,1.037,task,ha="center",transform=a.transAxes)
    for i,step in enumerate(("Half step","Quarter step")):
        a.text(.25+i/2,-.166,step,ha="center",weight="bold",transform=a.transAxes)
    for i in range(7):
        a.axvline(i+.5,lw=3.2 if i==3 else 1.45 if i%2 else .6,color="white")
        a.axhline(i+.5,lw=3 if i in (3,5) else .6,color="white")
    y=np.arange(8)
    b.set_ylim(7.5,-.5)
    b.set_yticks(y,TESTS)
    b.set_xlim(-.9,33)
    b.set_xticks([0,8,16,24,32])
    b.set_xlabel("Blocks out of 32",labelpad=6)
    b.axvspan(25,32.7,color="#eef5f4",lw=0,zorder=-1)
    b.axvline(25,color=TEAL,lw=.95,ls="--")
    b.axhline(2.5,lw=1,color=STROKE)
    b.grid(axis="x")
    for i,(label,color) in enumerate(zip(TASK,COLOR,strict=True)):
        offset=-.155+i*.31
        b.scatter(counts[:,i],y+offset,s=25,color=color,marker=("o","s")[i],lw=.6,ec="white",
                  label=label,zorder=3)
        for j,k in enumerate(counts[:,i]):
            b.text(k+(.9 if k<29 else -.9),j+offset,str(k),va="center",color=color,
                   ha="left" if k<29 else "right",size=8.15)
    b.legend(loc="lower left",bbox_to_anchor=(-.056,1.002),frameon=False,ncol=2,
             handletextpad=.05,columnspacing=.9,borderpad=0)
    b.text(1.02,1.036,"25 needed",ha="right",color=TEAL,transform=b.transAxes)
    for ax in (a,b):
        ax.tick_params(length=0,pad=4)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(.026,.068,"A   Multipliers use the unit-root gain. The last two rows attenuate one direction at output 1.2. "
             "Excess requires a finite witness.",fontsize=9,color=GRAY)
    fig.text(.026,.028,"B   Each event counts once per refit. The first three require both estimators at both time steps. "
             "The last five use W at 0.9 of the unit-root gain.",fontsize=9,color=GRAY)
    return fig


def comparison(x):
    style()
    fig,axes=plt.subplots(1,2,figsize=(10.6,8.65))
    fig.subplots_adjust(top=.838,bottom=.146,left=.189,right=.907,wspace=.35)
    fig.text(.029,.936,"W at 90% of the unit-root gain versus all other policies",
             fontsize=15,weight="bold")
    fig.text(.029,.895,"Paired gain differences at 500 decisions    /    Half time step   ·   32 blocks   ·   "
             "256 shared starts per block",fontsize=10,color=GRAY)
    limits=x[np.isfinite(x)]
    lo,hi=min(0.,limits.min(initial=0.)),max(0.,limits.max(initial=0.))
    pad=max(.5,(hi-lo)*.044)
    for j,ax in enumerate(axes):
        ax.set_title(TASK[j],loc="left",pad=7,color=COLOR[j])
        ax.set_ylim(len(PAIRS)-.5,-.5)
        ax.set_yticks(range(len(PAIRS)),[name(k) for k in PAIRS] if j==0 else [""]*len(PAIRS))
        ax.set_xlim(lo-pad,hi+pad)
        ax.grid(axis="x")
        ax.tick_params(axis="y",length=0,pad=6)
        ax.spines["left"].set_visible(False)
        ax.axvline(0,color=INK,lw=.87)
        ax.set_xlabel("Difference in mean gain (pp)")
        ax.text(1.204,1.016,"Δ gain",ha="right",transform=ax.transAxes,color=GRAY)
        for i,(key,(d,l,h)) in enumerate(zip(PAIRS,x[j],strict=True)):
            if i and PAIRS[i-1][0]!=key[0]:
                ax.axhline(i-.5,lw=.8,color=STROKE)
            if i%2==0:
                ax.axhspan(i-.5,i+.5,color="#f5f8fa",lw=0,zorder=-1)
            if np.isfinite(d):
                ax.plot([l,h],[i,i],color=COLOR[j],lw=1.35,zorder=3)
                ax.scatter([d],[i],s=24,color=COLOR[j],edgecolor="white",lw=.55,zorder=4)
                label=f"{d:+.2f}".replace("-","−") if abs(d)>=.005 else ("0" if d==0 else f"{d:+.2g}")
            else:
                label="n/a"
            ax.text(1.204,i,label,ha="right",va="center",fontsize=8.3,transform=ax.get_yaxis_transform())
    fig.text(.029,.068,"Positive differences favor W at 0.9 g∗. Lines give pointwise 95% intervals from 20,000 paired block resamples.",
             fontsize=9.1,color=INK)
    fig.text(.029,.044,"C and F estimate the current field. G and L estimate the load. The first of each pair is recurrent, the second linear.",
             fontsize=9.1,color=GRAY)
    fig.text(.029,.02,"Full and span denote the action spaces. pp = percentage points. Missing gains are marked n/a. "
             "All 26 comparisons are shown.",fontsize=9.1,color=GRAY)
    return fig


def draw(results,out):
    matrix,counts,x=load(results/"wave10_archive/return")
    save(stress(matrix,counts),out,"return_events")
    save(comparison(x),out,"return_utility")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    draw(args.results,args.out or args.results/"wave10_figures")
