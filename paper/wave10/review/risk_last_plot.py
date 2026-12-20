"""Plot pulse costs, terminal enclosures and the value of a noisy renewal alert."""
import argparse
import csv
from pathlib import Path
import numpy as np


def inputs(root):
    def read(label):
        with (root/("last_"+label+".csv")).open(encoding="utf8") as f:
            return [q for q in csv.DictReader(f) if q["fit"]=="0" and q["start"]=="9"
                    and q["local_path"]=="1" and q["t"] in ("493","494")]
    seq=read("history")
    x=read("clock")
    [bit]=read("bit")
    hold={int(q["t"]):q for q in x}
    if not (len(seq)==13 and len(x)==2 and hold[493]["total"]=="1" and hold[494]["hold"]=="1"
            and hold[494]["renewal"]=="-1" and bit["t"]=="494" and bit["denominator"]=="6"):
        raise ValueError("unaligned comparison")
    return seq,hold,bit


def draw(root):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    mpl.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":8.0,
                         "axes.labelsize":8.0,"xtick.labelsize":7.5,"ytick.labelsize":7.5,
                         "axes.axisbelow":True,"mathtext.fontset":"dejavusans"})
    seq,table,bit=inputs(root)
    ink="#17283a"
    text="#415365"
    grid="#e0e7ec"
    first,second="#a54713","#1762a1"
    gain="#007164"
    fig,(a,b,c)=plt.subplots(1,3,figsize=(7.18,2.06),gridspec_kw={"width_ratios":[1.1,.84,1.1]})
    fig.subplots_adjust(left=.076,right=.988,wspace=.31,top=.80,bottom=.23)
    for ax,name in zip((a,b,c),("A   Through period 499","B   At 500","C   Value of an alert")):
        ax.set_title(name,color=ink,loc="left",size=8.55,pad=10,weight="bold")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a4b3bd")
        ax.spines["bottom"].set_linewidth(.65)
        ax.tick_params(axis="x",color="#8295a7",length=2.1,width=.65,pad=3,labelcolor=text)
        ax.tick_params(axis="y",color=text,length=0,pad=2.5,labelcolor=text)
        ax.grid(axis="y",color=grid,linewidth=.65)
        ax.xaxis.label.set_color(text)
    for ax in (a,b):
        ax.set_ylim(-.096,.079)
        ax.set_yticks([-.08,-.04,0,.04,.08],["−.08","−.04","0",".04",".08"])
        ax.axhline(0,color=ink,lw=.8,zorder=1)
    a.set_ylabel("Excess cost",labelpad=3,color=text)
    a.set_xlim(492.76,499.3)
    a.set_xticks([493,495,497,499])
    a.set_xlabel("Last period charged",labelpad=3)
    b.set_xlim(0,2)
    b.set_xticks([.26,.74,1.26,1.74],["H","R","H","R"])
    b.tick_params(labelleft=False)
    b.axvline(1,color="#b4c4cd",lw=.75,ls=":")
    b.set_xlabel("Pulse at 493     494",labelpad=3)
    for i,(t,col,m) in enumerate(((493,first,"o"),(494,second,"s"))):
        items=sorted((int(r["through"]),.5*(float(r["D_lo"])+float(r["D_hi"]))) for r in seq if int(r["t"])==t)
        if [x for x,y in items]!=list(range(t,500)) or max(y for x,y in items)>=0:
            raise ValueError("prefix signs")
        a.plot(*zip(*items),color=col,marker=m,ms=3.15,lw=1.5,label="Pulse at "+str(t))
        a.text(493.09,.048-.032*i,"Pulse at "+str(t),color=col,weight="bold",fontsize=7.4)
        for k,x in (("hold",.26),("renew",.74)):
            x+=i
            lo,hi=[float(table[t][k+"_"+q]) for q in ("lo","hi")]
            if hi-lo<.004:
                b.plot(x,.5*(hi+lo),m,ms=4.35,color=col)
            else:
                b.plot([x,x],[lo,hi],lw=2.05,color=col,marker="_",ms=7,mew=1.1)
    b.text(.50,-.06,"Both\nlose",ha="center",color=first,fontsize=7.5,weight="bold",va="center")
    b.text(1.50,-.06,"Sign\nchanges",ha="center",color=second,fontsize=7.5,weight="bold",va="center")
    x=np.linspace(0,.5,301)
    c.set_yticks([0,.5,1],["0","½","1"])
    c.set_xticks([0,1/6,.25,.4,.5],["0","⅙",".25",".4",".5"])
    c.set_xlim(-.009,.505)
    c.set_ylim(-.005,1.035)
    c.set_xlabel("Alert error probability",labelpad=3)
    y0,y1=[np.maximum(0,1-x/float(bit["cost_threshold_"+k])) for k in ("lo","hi")]
    c.fill_between(x,y0,y1,color="#97d6c4",alpha=.95,lw=0)
    c.plot(x,y0,color=gain,lw=1.15)
    c.plot(x,y1,color=gain,lw=1.15)
    c.plot(x,np.maximum(0,1-6*x),color="#69468c",ls="--",lw=1.55,clip_on=False)
    c.axvline(.25,color=text,ls=":",lw=1.05)
    c.text(.27,.78,"Cost",color=gain,fontsize=7.5,weight="bold")
    c.text(.012,.14,"Sign\nerror",color="#69468c",fontsize=7.5,weight="bold")
    c.annotate("",xy=(.25,.265),xytext=(.288,.735),arrowprops=dict(arrowstyle="-",color=gain,lw=.8))
    return fig


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    fig=draw(args.root)
    args.out.mkdir(exist_ok=True,parents=True)
    fig.savefig(args.out/"last_bit.png",dpi=220)
    fig.savefig(args.out/"last-bit.pdf",metadata={"CreationDate":None,"ModDate":None,"Creator":None,
                "Author":None,"Producer":None})
