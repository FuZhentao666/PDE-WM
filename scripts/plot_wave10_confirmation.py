"""Show every H500 primary effect, replication vote and matched risk summary."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plot_wave10_step import BLUE, GRAY, INK, OCHRE, RED, STROKE, TEAL, save, style
from scripts.wave10_report_tables import FLOWS, ARMS, REFS, Study, panel, overview, export_overview, num
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D


def interval(ax, y, values, color, marker):
    value, lo, hi = map(num, values)
    if None in (value, lo, hi):
        ax.text(.02,y,"unavailable",color=RED,size=8,transform=ax.get_yaxis_transform(),
                va="center",ha="left")
        return
    ax.plot([lo,hi],[y,y],lw=2.2,color=color,zorder=2,solid_capstyle="round")
    ax.plot(value,y,marker=marker,color=color,mec="white",mew=.6,ms=6,zorder=3)


def draw(study, out):
    style()
    fig = plt.figure(figsize=(12.6,8.0))
    table = list(overview(study))
    grid = fig.add_gridspec(3,3,width_ratios=[1.08,.37,1.13],left=.086,right=.975,
                            bottom=.145,top=.788,wspace=.226,hspace=.52)
    fig.text(.026,.936,"Does the trained contrast observer improve long-run control?",
             fontsize=16.5,weight="bold")
    fig.text(.027,.887,"500 decisions    /    Matched starts and action limits    /    Pointwise 95% intervals    /    Higher gain favors C",
             color=GRAY,fontsize=10)
    subtitles = ["Gain difference vs each reference (pp)", "Valid wins", "Controller outcomes on the crossed panel"]
    for j, label in enumerate(subtitles):
        x = grid[0,j].get_position(fig).x0
        fig.text(x,.831,label,weight="bold",size=10.1)
    for i, (e, name) in enumerate(FLOWS.items()):
        a, b, c = [fig.add_subplot(grid[i,j]) for j in range(3)]
        a.axvline(0.,color=INK,lw=.9,ls=(0,(4,3)),zorder=1)
        a.grid(axis="x",color=STROKE)
        a.set_ylim(3.55,-.55)
        a.set_yticks(range(4),[f"C vs {ARMS[r]}" for r in REFS])
        a.xaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=3))
        a.tick_params(axis="y",length=0)
        a.margins(x=.09)
        a.text(-.161,1.054,name,transform=a.transAxes,fontsize=11.5,weight="bold")
        b.set_ylim(3.55,-.55)
        b.set_xlim(0,46)
        b.axis("off")
        b.axvline(25.5,ymin=.044,ymax=.965,color=INK,ls=":",lw=1.1,zorder=3)
        for j, r in enumerate(t for t in table if t["env"] == e):
            interval(a,j-.16,(r["delta_gain_pp"],r["delta_gain_pp_lo"],r["delta_gain_pp_hi"]),BLUE,"o")
            interval(a,j+.16,(r["independent_gain_pp"],r["independent_lo"],r["independent_hi"]),OCHRE,"D")
            w = r["wins"]
            b.barh(j,32,height=.29,color=STROKE)
            b.barh(j,w,height=.29,color=TEAL if w>=26 else GRAY)
            b.text(34,j,f"{w}/32",ha="left",va="center",fontsize=8.6)
        c.set_xlim(0,1)
        c.set_ylim(4.62,-1.3)
        c.axis("off")
        columns = [("Gain","mean_gain_pct",1), ("Adverse","negative_or_nonfinite_rate",100),
                   ("CVaR10","cvar10_pct",1), ("Failure","observed_failure_rate",100)]
        coords = (.267,.492,.75,.988)
        for x, (label, _, _) in zip(coords, columns):
            c.text(x,-.86,label,weight="bold",ha="right",va="center",size=8.45)
        c.axhspan(-.45,.45,color="#EBF3F9")
        for j,(arm,label) in enumerate(ARMS.items()):
            g = study.groups[panel(e,arm)]
            c.text(.008,j,label,ha="left",va="center",size=8.7,weight="bold" if not j else "normal")
            for x, (col,key,mult) in zip(coords,columns):
                z = num(g[key])
                value = "N/A" if z is None else f"{mult*z:.2f}%"
                c.text(x,j,value,va="center",ha="right",size=8.6,color=RED if z is None else INK)
    handles = [Line2D([],[],color=k,marker=m,ms=5,lw=1.5,label=name)
               for k,m,name in [(BLUE,"o","5 datasets × 8 training labels"),(OCHRE,"D","32 refitted blocks")]]
    fig.legend(handles=handles,ncol=2,frameon=False,loc="lower left",bbox_to_anchor=(.02,.054),fontsize=9)
    fig.text(.466,.079,"A valid win needs positive mean gain difference and no relevant alarm on all 256 starts.",
             color=GRAY,fontsize=8.4)
    fig.text(.027,.028,"The dotted count threshold marks 26/32 wins in the original 53-test family. Each fixed rule has one fit per dataset. A missing value is shown as N/A.",
             color=GRAY,fontsize=8.35)
    save(fig,out,"confirmation")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path)
    p.add_argument("--figures",type=Path)
    args = p.parse_args()
    study = Study.load(args.results)
    export_overview(study,args.out or args.results/"wave10_archive"/"overview")
    draw(study,args.figures or args.results/"wave10_figures")
