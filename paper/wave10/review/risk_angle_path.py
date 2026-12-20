"""Time-resolved costs and coverage for the selected conditional Jets example."""
import argparse
from fractions import Fraction as F
from pathlib import Path
import numpy as np
if __package__:
    from . import risk_angle_review as r
else:
    import risk_angle_review as r

Z,B=r.Z,r.SPLIT


def timeline(traces):
    """Use the same rational partition at all new payment times."""
    total=64*B
    for t in range(50,101):
        if t<=82:
            h=traces[0]["trace"][t]
            x=h["poly"][0]
            lo=low=F(x-h["error"],Z)
            hi=high=F(x+h["error"],Z)
            pos,neg=total*int(lo>0),total*int(hi<0)
        else:
            rows=[q["trace"][t-82] for q in traces[1:]]
            r.need(len(rows)==64 and all(h["t"]==t for h in rows),"missing payment")
            cells=[y for h in rows for y in r.enclosure(h["poly"],h["error"])]
            lo=min(F(a,Z*B**4) for a,b in cells)
            hi=max(F(b,Z*B**4) for a,b in cells)
            means=[r.average(h["poly"],h["error"]) for h in rows]
            low=sum(a for a,b in means)/64
            high=sum(b for a,b in means)/64
            pos=sum(a>0 for a,b in cells)
            neg=sum(b<0 for a,b in cells)
        r.need(lo<=low<=high<=hi and 0<=pos+neg<=total,"inconsistent cost or signs")
        yield dict(t=t,lower=r.decimal(lo),upper=r.decimal(hi,True),mean_lower=r.decimal(low),
                   mean_upper=r.decimal(high,True),positive=pos,negative=neg,unresolved=total-pos-neg,
                   parts=total,phase=int(83<=t<=91))


def draw(records,cells,risks):
    if __package__:
        from . import risk_feedback_figures as f
    else:
        import risk_feedback_figures as f
    plt=f.plt
    fig,(a,b)=plt.subplots(1,2,figsize=(10.95,5.1),gridspec_kw=dict(width_ratios=(1.18,1)))
    fig.subplots_adjust(left=.072,bottom=.245,top=.743,right=.971,wspace=.205)
    fig.text(.027,.92,"The same pulse can save more often than it loses and still cost more on average",
             size=13.6,weight="bold",color=f.INK)
    fig.text(.028,.859,"One Jets history. Only the vertical forcing phase in periods 83–91 varies. No commands follow the period-50 pulse.",
             size=10.1,color=f.TEXT)
    for ax in (a,b):
        f.spine(ax)
        ax.grid(False)
        ax.grid(axis="y",color=f.FINE,lw=.72)
        ax.axhline(0,color=f.TEXT,lw=1.05)
        ax.set_ylim(-.236,.438)
        ax.set_yticks(np.arange(-.2,.41,.1))
    a.set_title("A   Cumulative cost of the pulse minus zero",loc="left",color=f.INK,weight="bold",size=10.1,pad=10)
    a.set_ylabel("Excess cost",fontsize=10,color=f.TEXT)
    time=lambda key:np.array([float(x[key]) for x in records])
    t=time("t")
    L,U=time("lower"),time("upper")
    A,H=time("mean_lower"),time("mean_upper")
    a.set_xlabel("Last period included in the bill",fontsize=9.6,color=f.TEXT,labelpad=7)
    a.set_xlim(49,101)
    a.set_xticks([50,60,70,80,90,100])
    a.axvspan(82.5,91.5,facecolor="#FFF0CC",alpha=.78,zorder=-3)
    a.text(87,.368,"Hidden\nphase",ha="center",va="center",fontsize=8.6,color=f.GOLD)
    a.fill_between(t,L,U,color="#96BDDE",alpha=.56,lw=0)
    a.plot(t,(A+H)*.5,color=f.BLUE,lw=1.85)
    a.scatter([57,58],[(A[7]+H[7])*.5,(A[8]+H[8])*.5],c=[f.GOOD,f.BAD],zorder=6,s=22)
    a.annotate("First excess at 58",xy=(58,A[8]),xytext=(51,.162),fontsize=9,color=f.BAD,
               arrowprops=dict(arrowstyle="->",color=f.BAD,lw=.9))
    a.text(51,-.192,"Eight cumulative savings",size=8.7,color=f.GOOD)
    a.plot([50,57],[-.119,-.119],lw=1.6,color=f.GOOD,marker="|",ms=6)
    a.annotate("All phases",xy=(99,-.095),xytext=(76,-.173),fontsize=8.7,color=f.TEXT,
               arrowprops=dict(arrowstyle="->",lw=.85,color=f.TEXT))
    b.set_title("B   Cost at 100 across the allowed phase",loc="left",color=f.INK,weight="bold",size=10.1,pad=10)
    b.set_xlim(0,1)
    b.set_xticks([0,.25,.5,.75,1])
    b.set_xlabel("Conditional quantile of the hidden angle",fontsize=9.6,color=f.TEXT,labelpad=7)
    x=np.arange(65)/64
    low=np.array([float(c["lower"]) for c in cells])
    high=np.array([float(c["upper"]) for c in cells])
    for y,col in ((high,f.BAD),(low,f.GOOD)):
        y=np.maximum(0,y) if col==f.BAD else np.minimum(0,y)
        b.stairs(y,x,fill=True,color=col,alpha=.15,linewidth=0.)
    b.vlines(x[:-1]+1/128,low,high,lw=2.3,color=np.where(low>0,f.BAD,np.where(high<0,f.GOOD,f.INK)),zorder=4)
    b.axhline(float(risks["mean_D"]["lower"]),lw=1,ls="--",color=f.BLUE)
    b.text(.625,.063,"Mean > +0.028",fontsize=9.4,color=f.BLUE,weight="bold")
    b.text(.058,.132,"Loss",color=f.BAD,size=10,weight="bold")
    b.text(.815,-.092,"Saving",color=f.GOOD,size=9.5,weight="bold")
    b.text(.46,.34,"Savings occur in\nmore than half\nof the interval.",va="center",size=9.8,color=f.INK)
    fig.text(.028,.086,"Blue shows the midpoint of the mean bounds and the outer cost range. Each vertical mark bounds costs in one of 64 intervals.",
             fontsize=9.0,color=f.TEXT)
    fig.text(.028,.042,"Exact-real discrete RK4 on the 64² grid, conditional on one selected history. This probability concerns the hidden angle only.",
             fontsize=9.0,color=f.TEXT)
    return fig


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--figures",type=Path)
    p.add_argument("--format",choices=("png","pdf","svg"),nargs="+",default=["png"])
    args=p.parse_args()
    _,traces,_=r.study(args.root)
    rows=list(timeline(traces))
    cells,metrics=r.calculate(traces)
    scores={q["metric"]:q for q in metrics}
    end=rows[-1]
    for side in ("lower","upper"):
        r.need(scores["mean_D"][side]==end["mean_"+side],"last mean differs")
    r.need(sum(q["positive"] for q in cells)==end["positive"] and
           sum(q["negative"] for q in cells)==end["negative"],"last signs differ")
    r.rt.write_table(args.out/"angle_time.csv",rows)
    if args.figures:
        if __package__:
            from . import risk_feedback_figures as f
        else:
            import risk_feedback_figures as f
        with f.plt.rc_context({"font.family":"DejaVu Sans","pdf.fonttype":42,"svg.hashsalt":"angle-time"}):
            f.save(draw(rows,cells,scores),args.figures,"angle_path",args.format)


if __name__=="__main__":
    main()
