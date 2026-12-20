"""Compare directional support before a jump and a single future forcing intervention."""
import argparse
from pathlib import Path

import numpy as np
if __package__:
    from . import risk_feedback_figures as f
    from .risk_tables import require
else:
    import risk_feedback_figures as f
    from risk_tables import require

plt = f.plt
METHODS = ("global_work", "local_work", "intersection")
SCHEMES = ("low","fine","full","ultra","ultra_full")
COLORS = (f.TEXT, "#68A3C6", f.BLUE, "#D68A4B", f.BAD)
MARKERS = ("o", "^", "s", "v", "D")


def phase(src):
    rows = f.data(src,"one_phase")
    index = {(r["env"], int(r["first"]), int(r["last"]), r["axis"], r["scheme"]):r for r in rows}
    pairs = f.data(src,"one_phase_pairs")
    support = {(r["env"],int(r["first"]),int(r["last"]),r["axis"]): int(r["robust_pair"]) for r in pairs}
    require(len(index)==len(rows)==90 and len(pairs)==len(support)==18,"phase coverage")
    fig, axes = plt.subplots(4,5,figsize=(12.3,8.45))
    fig.subplots_adjust(left=.115,right=.98,top=.815,bottom=.131,hspace=.59,wspace=.14)
    fig.text(.029,.94,"Can a single future phase change the value of a fixed action?",
             size=16.5,weight="bold",color=f.INK)
    fig.text(.03,.893,"Cost of the period-50 pulse minus no pulse through H100. Both branches stop acting after period 50.",
             size=10.5,color=f.TEXT)
    leg = [f.key(name,c,True,marker) for name,c,marker in zip(
            ("64² throughout", "128² from 50", "128² throughout", "256² from 50", "256² throughout"),
            COLORS, MARKERS)]
    fig.legend(handles=leg,ncols=5,loc="center",bbox_to_anchor=(.51,.855),frameon=False,
               fontsize=9.3,columnspacing=2.8,handletextpad=.35)
    for e, env in enumerate(("turb","jets")):
        segments = sorted({(k[1],k[2]) for k in index if k[0]==env})
        require(len(segments)==5-e,"segment count")
        take = [float(row["d"+str(j)]) for row in rows if row["env"]==env
                for j in range(5) if row["d"+str(j)]]
        require(len(take)>0,"all unavailable")
        limits = min([0.]+take),max([0.]+take)
        span = max(limits[1]-limits[0],1.e-8)
        for a, axis in enumerate(("y","x")):
            for h,(start,end) in enumerate(segments):
                k = env,start,end,axis
                ax = axes[2*e+a,h]
                f.spine(ax)
                ax.grid(False)
                ax.grid(axis="y",color=f.FINE,lw=.7)
                ax.set_ylim(limits[0]-.12*span,limits[1]+.13*span)
                ax.yaxis.set_major_locator(f.MaxNLocator(nbins=4))
                ax.axhline(0.,lw=1.,color=f.TEXT)
                ax.set_xlim(-.52,4.52)
                ax.set_xticks(range(5), [".1",".3",".5",".7",".9"] if a else [""]*5)
                ax.tick_params(axis="x",pad=2)
                if h:
                    ax.tick_params(labelleft=False)
                else:
                    center = sum((ax.get_position().ymin,ax.get_position().ymax))/2
                    fig.text(.026,center,env.capitalize()+"\n"+axis+" phase",fontsize=10.5,weight="bold",
                             va="center",color=f.INK,linespacing=1.45)
                label = f"Periods {start}–{end}"
                if support[k]:
                    label += "   ◆"
                    ax.set_facecolor("#E6F5F2")
                ax.set_title(label,loc="left",color=f.GOOD if support[k] else f.INK,size=9.5,
                             weight="bold" if support[k] else "normal",pad=4)
                for i, b in enumerate(SCHEMES):
                    row = index[(*k,b)]
                    y = np.array([float(row["d"+str(j)] or "nan") for j in range(5)])
                    ok = np.isfinite(y)
                    x = np.arange(5)+(i-2)*.13
                    ax.scatter(x[ok],y[ok],c=COLORS[i],marker=MARKERS[i],s=13,edgecolor="none",zorder=4)
                    if not ok.all():
                        ax.scatter(x[~ok],np.full((~ok).sum(),.98),marker="x",s=16,c=f.BAD,
                                   transform=ax.get_xaxis_transform())
    for ax in axes[2:,4]:
        ax.axis("off")
    fig.text(.833,.412,"Reading each panel",size=10.4,weight="bold",color=f.INK)
    fig.text(.833,.382,"Horizontal position gives\nthe quantile of a feasible\nphase change. Each color\nis a separate replay.",va="top",size=9.4,color=f.TEXT,linespacing=1.45)
    fig.text(.833,.253,"◆   Both signs persist",size=10,weight="bold",color=f.GOOD)
    fig.text(.833,.225,"One value costs more and\nanother saves cost on all\nfive numerical replays.",size=9.4,va="top",color=f.TEXT,linespacing=1.45)
    fig.text(.03,.055,"One historical start per flow. Only the named phase varies. All amplitudes, switching dates and other phases stay fixed.",
             fontsize=9.5,color=f.TEXT)
    fig.text(.03,.024,"Rows use a common cost scale within each flow. Symbol offsets separate replays at the same quantile.",
             fontsize=9.5,color=f.TEXT)
    return fig


def series(rows):
    groups = {k:{} for k in METHODS}
    for row in rows:
        key = int(row["fit"]),int(row["slot"])
        method = row["method"]
        require(method in groups and key not in groups[method],"duplicate input")
        groups[method][key] = row
    keys = sorted(groups[METHODS[0]])
    require(len(keys) and all(sorted(d)==keys for d in groups.values()), "pairing")
    by = lambda method,name: np.array([float(groups[method][k][name]) for k in keys])
    q = np.stack([by(k,"probability_width") for k in METHODS])
    require(q.min()>=-1.e-10 and q.max()<=1.+1.e-10 and np.all(q[2]<=q[:2]+1.e-9),"width consistency")
    signs = np.stack([by(k,"decided") for k in METHODS])
    major = np.stack([by(k,"majority") for k in METHODS])
    require(np.all(signs<=major) and np.all(signs[:2]<=signs[2]),"support consistency")
    return q,signs,major


def sectors(src):
    rows = f.data(src,"sector_starts")
    fig, axes = plt.subplots(2,2,figsize=(10.9,6.75),gridspec_kw={"width_ratios":[1.06,1.]})
    fig.subplots_adjust(left=.103,right=.954,top=.764,bottom=.164,wspace=.42,hspace=.6)
    fig.text(.029,.925,"How much does a local expansion resolve before the first turn?",
             size=16,weight="bold",color=f.INK)
    fig.text(.03,.87,"Turb   /   Effect of phase on the first post-switch pulse cost contrast. Both drives have the same new amplitude.",
             size=10.2,color=f.TEXT)
    colors = (f.BLUE, f.GOLD, f.GOOD)
    names = ("One global expansion", "Nine local expansions", "Intersection")
    signs = ("o","s","D")
    fig.legend(handles=[f.key(k,c,True,z) for k,c,z in zip(names,colors,signs)],loc="center",
               bbox_to_anchor=(.49,.82),ncols=3,columnspacing=2.8,frameon=False,fontsize=9.5)
    for g, grid in enumerate(("low","fine")):
        a,b = axes[g]
        q,d,m = series([r for r in rows if r["grid"]==grid])
        n = q.shape[1]
        f.spine(a)
        f.spine(b)
        a.set_title(("64²" if g==0 else "128²")+"   /   Width of probability interval",
                    loc="left",color=f.INK,size=10.5,weight="bold",pad=9)
        a.set_xlim(-.015,1.02)
        a.set_ylim(-.018,1.046)
        a.set_xticks(np.linspace(0,1,6))
        a.set_yticks([0,.25,.5,.75,1],["0","25","50","75","100%"])
        a.set_ylabel("Share at or below",color=f.TEXT,size=9,labelpad=5)
        b.set_title(f"Resolved signs out of {n} histories",loc="left",color=f.INK,size=10.5,weight="bold",pad=9)
        b.set_yticks([0,1],["Every turn","Majority"])
        b.tick_params(axis="y",pad=8)
        b.set_ylim(-.46,1.46)
        b.set_xlim(0,n*1.13)
        b.xaxis.set_major_locator(f.MaxNLocator(nbins=5,integer=True))
        for i, (col, marker) in enumerate(zip(colors,signs)):
            ordered = np.sort(q[i])
            x = np.r_[0., ordered, 1.]
            a.step(x,np.r_[0.,np.arange(1,n+1)/n,1.],where="post",color=col,
                   lw=(1.4,1.8,1.45)[i],ls=("-","--",":")[i])
            a.scatter([ordered[(n-1)//2]],[(n//2)/n],color=col,marker=marker,s=22,zorder=4)
            for j, arr in enumerate((d,m)):
                count = int(arr[i].sum())
                height = j+(1-i)*.245
                b.hlines(height,0,count,color=col,alpha=.54,lw=2)
                b.scatter(count,height,color=col,s=28,marker=marker,zorder=4,clip_on=False)
                b.text(count+.03*n,height,str(count),color=col,va="center",size=9.2,weight="bold")
    fig.text(.03,.075,"Every turn requires one sign over the entire allowed drive support. A majority only requires a probability bound beyond ½.",
             fontsize=9.2,color=f.TEXT)
    fig.text(.03,.037,"The two grids reuse the same physical inputs. Both criteria concern only the first post-switch period.",
             fontsize=9.2,color=f.TEXT)
    return fig


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("src",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--names",nargs="+",choices=("one_phase","sectors"),default=["one_phase","sectors"])
    p.add_argument("--format",nargs="+",choices=("png","pdf","svg"),default=["png"])
    a=p.parse_args()
    with plt.rc_context({"font.family":"DejaVu Sans","axes.unicode_minus":True,"pdf.fonttype":42,
                         "svg.hashsalt":"wave10-phase-figures"}):
        for k in a.names:
            f.save(dict(one_phase=phase,sectors=sectors)[k](a.src),a.out,k,a.format)
