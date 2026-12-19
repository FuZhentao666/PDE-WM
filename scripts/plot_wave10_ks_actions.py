"""Matched physical decisions from the development KS branch archive."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.plot_wave10_step import INK, BLUE, TEAL, GRAY, STROKE, rows, save, style
from scripts.plot_wave10_ks_histories import MODELS, LOSSES, interval
import matplotlib.pyplot as plt
import numpy as np


def draw(results,out):
    style()
    values = rows(results/"wave10_archive/ks_actions/groups.csv")
    grid = {(r["model"],r["loss"]):r for r in values if r["history"]=="both" and r["segment"]=="after_initial"}
    if len(values)!=120 or set(grid)!=set(product(MODELS,LOSSES)):
        raise ValueError("Missing fixed-history comparisons")
    for r in values:
        if not np.isclose(float(r["delta_error"]),float(r["delta_assimilation"])+float(r["delta_cross"])) or not np.isclose(
                float(r["save_six"]),float(r["mean_regret_whole"])-float(r["mean_regret_carry"])):
            raise ValueError("Inconsistent contrast or regret")
    figure(grid,out,"ks_actions","KS development    /    128 shared starts × 3 observer labels    /    Same field, measurements, prior actions and warm plan",
           "Pointwise 95% intervals use paired resampling over two datasets, three labels and starts. S and C denote state and contrast training.")


def figure(grid,out,name,subtitle,note,*,wide=False):
    fig,axes = plt.subplots(1,4,figsize=(14.5,5.85))
    fig.subplots_adjust(left=.089,right=.975,top=.706,bottom=.261,wspace=.285)
    fig.text(.032,.92,"Does a better field estimate select a cheaper plan?",size=17,weight="bold")
    fig.text(.033,.852,subtitle,color=GRAY,size=10.1)
    labels = [m+"   "+s for m in ("Linear","Free","pH","GRU") for s in ("S","C")]
    cols = (("A    Spatial RMS error","delta_rmse","Carry minus whole"),
            ("B    Contrast error²","delta_error","Carry minus whole"),
            ("C    First-period savings","save_one","Whole cost minus carry cost"),
            ("D    Six-period savings","save_six","Whole minus carry per period"))
    for i,(ax,(title,key,caption)) in enumerate(zip(axes,cols)):
        ax.set_title(title,loc="left",pad=21)
        ax.text(0,1.027,caption,color=GRAY,fontsize=8.5,transform=ax.transAxes)
        ax.set_ylim(7.6,-.6)
        ax.set_yticks(range(8),labels if not i else [""]*8)
        ax.tick_params(axis="y",length=0,pad=8)
        ax.grid(axis="x",lw=.54)
        ax.axvline(0,color=INK,lw=.85,zorder=2)
        ax.spines["left"].set_visible(False)
        for y in (1.5,3.5,5.5):
            ax.axhline(y,color=STROKE,lw=.85)
        for j,pair in enumerate(product(MODELS,LOSSES)):
            if grid[pair][key] is None:
                ax.axhspan(j-.41,j+.41,color="#edf1f5",zorder=2)
                ax.text(.54,j,"NA",transform=ax.get_yaxis_transform(),ha="center",va="center",
                        weight="bold",fontsize=8.5,color=GRAY,zorder=3)
            else:
                interval(ax,grid[pair],key,j,(BLUE,TEAL)[j%2],("o","D")[j%2])
        ax.margins(x=.08)
        if wide and i<2:
            import matplotlib.ticker as ticker
            u = (.1,.01)[i]
            ax.set_xscale("symlog",linthresh=u)
            ticks = [-.1,0,1,1.e3,1.e6,1.e9] if i==1 else [0,u,10,1.e4,1.e7]
            labels_x = (["−0.1","0","1",r"$10^3$",r"$10^6$",r"$10^9$"] if i==1 else
                        ["0","0.1","10",r"$10^4$",r"$10^7$"])
            ax.set_xticks(ticks,labels_x)
            ax.xaxis.set_minor_locator(ticker.NullLocator())
            left,right = ax.get_xlim()
            ax.set_xlim(min(left,(-.08,-.25)[i]),right)
            for p in grid.values():
                if p[key] is not None and not (ax.get_xlim()[0]<=p[key+"_lo"]<=p[key+"_hi"]<=ax.get_xlim()[1]):
                    raise ValueError("Clipped interval")
        else:
            ax.locator_params(axis="x",nbins=5)
        ax.set_xlabel("Lower favors carry" if i<2 else "Higher favors carry",labelpad=8)
    fig.text(.033,.101,"Each point averages two fixed histories at 12 non-initial probes. Contrast error compares the predicted and physical cost gaps for the same two plans.",color=GRAY,size=9.1)
    fig.text(.033,.053,note,color=GRAY,size=9.1)
    save(fig,out,name)


def independent(results,out):
    style()
    records = rows(results/"wave10_archive/ks_block_branches/actions.csv")
    for q in (-4,-3):
        grid = {}
        for row in records:
            if (row["power"],row["history"],row["segment"])!=(str(q),"both","after_initial"):
                continue
            absent = int(row["missing_blocks"])
            if row["blocks"]!="32" or not 0<=absent<=32:
                raise ValueError("Incomplete decision branch grid")
            entry = grid.setdefault((row["model"],row["loss"]),{})
            for name,suffix in (("mean",""),("ci_low","_lo"),("ci_high","_hi")):
                if bool(row[name])==bool(absent):
                    raise ValueError("A missing block must withhold the summary")
                entry[row["metric"]+suffix] = None if absent else float(row[name])
        if set(grid)!=set(product(MODELS,LOSSES)):
            raise ValueError("Missing model")
        figure(grid,out,f"ks_branches_{-q}",
               f"Independent KS inputs    /    32 dataset and training pairs × 256 starts    /    Matched identification penalty {10.**q:g}",
               "Pointwise 95% intervals resample 32 blocks. S and C denote state and contrast training."+
               (" A and B use symmetric log axes. NA denotes one incomplete block." if q==-4 else
                " These decision probes are descriptive."),wide=q==-4)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path,default=ROOT/"results/wave10_figures")
    p.add_argument("--independent",action="store_true")
    args = p.parse_args()
    (independent if args.independent else draw)(args.results,args.out)
