"""Small development figures from verified risk tables. No data access beyond local CSVs."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

INK="#142E40"
TEXT="#43586A"
FINE="#DCE6EA"
GOOD="#006C67"
BAD="#AB4125"
BLUE="#2455AD"
GOLD="#AB6100"
WHITE="#FFFFFF"


def data(folder,name):
    with (folder/(name+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def save(fig,output,name,kind):
    output.mkdir(parents=True,exist_ok=True)
    for ext in kind:
        meta={"Creator":"Matplotlib"}
        if ext=="pdf":
            meta.update(CreationDate=None,ModDate=None)
        if ext=="svg":
            meta.update(Date=None)
        fig.savefig(output/(name+"."+ext),dpi=165,facecolor=WHITE,metadata=meta)
    plt.close(fig)


def spine(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both",length=0,labelsize=9,labelcolor=TEXT)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=FINE,linewidth=.7)


def key(label,c,filled=True,marker="o"):
    return Line2D([],[],color=c,label=label,marker=marker,markeredgewidth=1.4,markersize=6,
                  markerfacecolor=c if filled else WHITE,linestyle="none")


def numbers(x,d=1):
    return f"{x:+.{d}f}".replace("-","−") if abs(x)>.5*10**(-d) else "0"


def directions(src):
    groups=data(src,"direction_outcomes")
    names=("proposal","orient","proposal_min","field_min","field")
    labels=("Original C","C with sign correction","C at shared radius","Field at shared radius","Original field")
    fig,axes=plt.subplots(1,2,figsize=(11.2,4.65))
    fig.subplots_adjust(left=.203,right=.975,bottom=.22,top=.732,wspace=.14)
    fig.text(.028,.924,"Which part of the proposal changes long-run control?",weight="bold",size=17,color=INK)
    fig.text(.029,.85,"Two-step true-model preview for every rule   /   H500 gain over no action (%)",size=10.5,color=TEXT)
    for j,(env,ax) in enumerate(zip(("turb","jets"),axes)):
        spine(ax)
        ax.set_ylim(4.55,-.58)
        ax.set_xlim((-48,28) if not j else (25,66))
        ax.set_xticks([-40,-20,0,20] if not j else [30,40,50,60])
        ax.set_yticks(range(5),labels if not j else [""]*5)
        ax.tick_params(axis="y",labelsize=10,pad=12)
        ax.tick_params(axis="x",pad=5)
        ax.axhspan(1.55,3.45,color="#EEF6F7",zorder=-2)
        if j==0:
            ax.axvline(0,color=TEXT,lw=.96,ls="--")
        ax.set_title(env.capitalize(),loc="left",fontsize=12,color=INK,fontweight="bold",pad=9)
        for i,arm in enumerate(names):
            r,=[r for r in groups if r["env"]==env and r["h"]=="500" and r["arm"]==arm]
            a,b=float(r["gain"]),float(r["tail"])
            ax.plot([b,a],[i,i],lw=1.7,color="#9AAEB9")
            ax.scatter(b,i,s=50,facecolors=WHITE,edgecolors=GOLD,lw=1.6,zorder=3)
            ax.scatter(a,i,s=53,color=GOOD,zorder=3)
            ax.annotate(numbers(a),(a,i),xytext=(8,0),textcoords="offset points",ha="left",
                        va="center",color=GOOD,size=9,weight="bold",
                        bbox=dict(boxstyle="square,pad=.1",fc="#EEF6F7" if i in (2,3) else WHITE,ec="none"))
    fig.legend(handles=[key("Mean gain",GOOD),key("Worst tenth",GOLD,False)],loc="upper right",
               bbox_to_anchor=(.985,.965),ncols=2,columnspacing=1.,handletextpad=.3,frameon=False,fontsize=9)
    fig.text(.029,.085,"Shading marks the two rules that use the smaller of the two proposal lengths at each state.",
             fontsize=9,color=TEXT)
    fig.text(.029,.035,"Development only. Three fits × 16 starts per flow. Realized effort can differ after feedback.",
             fontsize=9,color=TEXT)
    return fig


def paired(src):
    """Each row is a single common start. No average replaces a trajectory."""
    rows=data(src,"screen")
    fig,axes=plt.subplots(2,3,figsize=(12.2,6.65))
    fig.subplots_adjust(left=.078,right=.97,bottom=.14,top=.762,wspace=.245,hspace=.50)
    fig.text(.031,.935,"What changes when the screen controls the trajectory?",fontsize=16,
             weight="bold",color=INK)
    fig.text(.032,.875,"Each line pairs a screen on the original path with a fresh feedback run. Values in % of zero-control cost.",
             fontsize=10,color=TEXT)
    for k,(env,variant,title) in enumerate((("turb","base","Turb"),("jets","base","Jets"),
                                           ("turb","hold","Turb · held forcing"))):
        for j,policy in enumerate(("bare","gate")):
            ax=axes[j,k]
            spine(ax)
            ax.set_ylim(5.65,-.65)
            ax.set_yticks(range(6),["C1","C2","C3","D1","D2","D3"])
            ax.tick_params(axis="y",pad=6)
            ax.tick_params(axis="x",pad=6)
            group=sorted((r for r in rows if (r["env"],r["variant"],r["policy"])==(env,variant,policy)),
                         key=lambda r:(r["proposal"],r["fit"]))
            if len(group)!=6:
                raise ValueError("missing pairs")
            vals=[]
            ax.axvline(0.,color=TEXT,ls="--",lw=.8)
            ax.axhline(2.5,color=FINE,lw=.8)
            ax.set_title(title+"    /    "+("zero margin" if not j else "calibrated"),loc="left",
                         fontsize=10.5,fontweight="bold",color=INK,pad=8)
            for i,r in enumerate(group):
                if int(r["valid"])==0:
                    ax.text(0.,i,"invalid",color=BAD,size=8)
                    continue
                a,b=float(r["offline_gain_proxy"]),float(r["closed_gain"])
                vals.extend([a,b])
                ax.plot([a,b],[i,i],lw=1.8,color="#879FAE",zorder=2)
                ax.scatter(a,i,facecolors=WHITE,edgecolors=BLUE,s=78,lw=1.4,zorder=3)
                ax.scatter(b,i,color=GOOD,s=25,lw=0,zorder=4)
            lo,hi=min([0.]+vals),max([0.]+vals)
            span=max(.1,hi-lo)
            ax.set_xlim(lo-.10*span,hi+.10*span)
            ax.xaxis.set_major_locator(MaxNLocator(5,min_n_ticks=3,steps=[1,2,2.5,5,10]))
    fig.legend(handles=[key("Original-path proxy",BLUE,False),key("Rerun gain",GOOD)],loc="upper right",
               bbox_to_anchor=(.98,.975),ncols=2,columnspacing=1.,handletextpad=.3,frameon=False,fontsize=9)
    fig.text(.032,.056,"Axes vary by panel. A ring with a central dot marks equal or visually indistinguishable values.",
             size=9,color=TEXT)
    fig.text(.032,.018,"One development start per fit and environment. C and D share each start. H500. Positive values favor control.",
             size=9,color=TEXT)
    return fig


def render(src,out,names,kinds):
    with plt.rc_context({"font.family":"DejaVu Sans","axes.unicode_minus":True,"pdf.fonttype":42,
                         "svg.hashsalt":"wave10-risk-figures"}):
        for name in names:
            save(dict(direction=directions,screen=paired)[name](src),out,name,kinds)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("src",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--names",nargs="+",choices=("direction","screen"),default=["direction","screen"])
    cli.add_argument("--format",nargs="+",choices=("png","svg","pdf"),default=["png"])
    a=cli.parse_args()
    render(a.src,a.out,a.names,a.format)
