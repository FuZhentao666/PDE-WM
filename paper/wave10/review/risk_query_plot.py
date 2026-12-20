"""Show a five-input certificate, the population query budget and one strict adaptivity gap."""
import argparse
import csv
from pathlib import Path
import numpy as np


def values(root):
    def rows(label):
        with (root/(label+".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    def belongs(x,k):
        return tuple(int(x[c]) for c in ("fit","start","t"))==k
    origin=(0,14,493)
    [record]=[x for x in rows("query_star") if belongs(x,origin)]
    idx=int(record["center"])
    vertices={int(x["index"]):x for x in rows("cube_vertices") if belongs(x,origin)}
    assert idx==7 and len(vertices)==16 and record["accepted"]=="1"
    order=[idx]+[idx^(1<<k) for k in (3,2,1,0)]
    costs=np.array([[float(vertices[k][v]) for v in ("lo","hi")] for k in order])
    assert costs[0,0]>0 and np.max(costs[1:,1])<0
    many=rows("query_summary")
    counts=np.array([[int(r["positive"]) for r in many if r["fit"]=="all" and int(r["accepted_only"])==j]
                      for j in range(2)])
    assert counts.shape==(2,5) and not counts[:,-1].any()
    [b]=[x for x in rows("query_contrast") if belongs(x,(0,8,494)) and x["k"]=="2"]
    scores=np.array([[float(b[k+"_"+v]) for v in ("lo","hi")] for k in ["fixed","pre","adaptive"]])
    assert np.all(scores[1:,1]<scores[:-1,0]) and b["accepted"]=="1"
    return costs,counts,scores


def draw(root):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    mpl.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":8.0,
                         "axes.labelsize":8.0,"xtick.labelsize":7.5,"ytick.labelsize":7.5,
                         "axes.axisbelow":True,"mathtext.fontset":"dejavusans"})
    costs,counts,scores=values(root)
    ink="#182b3d"
    dark="#364f63"
    line="#cedae2"
    teal,blue,orange="#006e64","#135f9e","#b34615"
    fig,(a,b,c)=plt.subplots(1,3,figsize=(7.16,2.06),gridspec_kw={"width_ratios":[1.12,1.04,1.04]})
    fig.subplots_adjust(left=.092,right=.989,wspace=.34,top=.799,bottom=.226)
    for ax,title in zip((a,b,c),("A   Change one input","B   Decisions still at risk","C   Two queries")):
        ax.set_title(title,loc="left",color=ink,fontsize=8.6,weight="bold",pad=11)
        ax.tick_params(axis="y",labelcolor=dark,length=0,pad=3)
        ax.tick_params(axis="x",labelcolor=dark,length=2.5,width=.65,color="#7f93a0",pad=3)
        ax.spines[["top","left","right"]].set_visible(False)
        ax.spines["bottom"].set_color("#9eafb9")
        ax.spines["bottom"].set_linewidth(.65)
        ax.xaxis.label.set_color(dark)
    amount=costs.mean(1)
    a.set_yticks(np.arange(5),["Base","Date","$y$ angle","$x$ angle","Amplitude"])
    a.set_ylim(4.55,-.53)
    a.set_xlim(-.97,.337)
    a.set_xticks([-.8,-.4,0],["−.8","−.4","0"])
    a.axvline(0,color=ink,lw=.78)
    for j,t in enumerate(amount):
        col=orange if t>0 else teal
        a.plot([0,t],[j,j],color=col,lw=2.7,solid_capstyle="butt")
        a.plot(t,j,"o",ms=3.95,color=col)
        a.text(min(t-.06,-.052) if t>-.49 else -.058,j+.02 if t>-.49 else j-.015,format(t,"+.3f").replace("-","−").replace("0.","."),
               ha="right",va="center",fontsize=7.3,
               color=col,bbox=dict(facecolor="white",edgecolor="none",pad=.45))
    a.set_xlabel("Excess cost at 500",labelpad=3)
    b.set_xlim(-.28,4.27)
    b.set_ylim(-1,66)
    b.set_yticks([0,20,40,60])
    b.grid(axis="y",color="#e3e9ed",lw=.68)
    b.set_xticks(range(5))
    b.set_xlabel("Coordinates queried",labelpad=3)
    for j,(row,marker,col) in enumerate(zip(counts,("o","s"),(blue,teal))):
        b.plot(range(5),row,color=col,marker=marker,ms=3.65,lw=1.45,ls="--" if j else "-")
        for i,num in enumerate(row[:4]):
            b.annotate(str(num),(i,num),xytext=(0,4 if not j else -10),textcoords="offset points",
                       color=col,fontsize=7.1,ha="center")
    b.text(2.05,57,"All 143",color=blue,weight="bold",size=7.3)
    b.text(.04,3,"Accepted 98",color=teal,weight="bold",size=7.3)
    c.set_xlim(0,.043)
    c.set_ylim(2.44,-.66)
    c.set_yticks([])
    c.set_xticks([0,.01,.02,.03,.04],["0",".01",".02",".03",".04"])
    c.set_xlabel("Worst-case regret",labelpad=3)
    for i,(t,label,col) in enumerate(zip(scores.mean(1),("Fixed pair","Random pair","Adaptive"),(dark,blue,teal))):
        c.text(0,i-.04,label,ha="left",va="bottom",color=col,fontsize=7.55,weight="bold")
        c.plot([0,t],[i+.17,i+.17],lw=3,color=col,solid_capstyle="butt")
        c.text(.042,i-.04,f"{t:.5f}".lstrip("0"),va="bottom",ha="right",color=col,size=7.45)
    return fig


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    fig=draw(args.root)
    fig.savefig(args.out/"query.pdf",metadata={"CreationDate":None,"ModDate":None,"Creator":None})
    fig.savefig(args.out/"query.png",dpi=220)


if __name__=="__main__":
    main()
