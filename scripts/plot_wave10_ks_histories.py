"""Show counterfactual estimates on the two observed KS histories."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.plot_wave10_step import INK, BLUE, TEAL, OCHRE, GRAY, RED, STROKE, rows, save, style
import matplotlib.pyplot as plt
import numpy as np

MODELS = ("linear","free","ph","gru")
LOSSES = ("state","contrast")
WINDOWS = ((0,1),(1,20),(20,100),(100,500),(0,500))


def data(results):
    values = rows(results/"wave10_archive/ks_histories/groups.csv")
    grid = {(v["model"],v["loss"],(int(v["start"]),int(v["stop"]))):v for v in values}
    if len(values) != 40 or set(grid) != set(product(MODELS,LOSSES,WINDOWS)):
        raise ValueError("Incomplete history panel")
    for v in values:
        terms = [float(v[k]) for k in ("estimator","history_numerator","history_denominator")]
        if not np.isclose(sum(terms),float(v["delta_relative"]),atol=1.e-10):
            raise ValueError("Non-additive relative error")
    return grid


def interval(ax, v, key, y, tone, mark="o", bar=False):
    point,lo,hi = (float(v[key+s]) for s in ("","_lo","_hi"))
    if bar:
        ax.barh(y,point,height=.43,color=tone,alpha=.23,zorder=2)
    ax.plot((lo,hi),(y,y),lw=1.6,color=tone,zorder=3,solid_capstyle="round")
    ax.scatter([point],[y],s=34,color=tone,marker=mark,ec="white",lw=.6,zorder=4)


def draw(results,out):
    style()
    grid = data(results)
    fig,axes = plt.subplots(1,3,figsize=(13.45,5.65),gridspec_kw={"width_ratios":[1.,1.14,1.02]})
    fig.subplots_adjust(left=.087,right=.97,top=.706,bottom=.264,wspace=.63)
    fig.text(.037,.926,"What changed when the controller changed its own inputs?",size=16.5,weight="bold")
    fig.text(.038,.86,"KS development    /    Carry minus whole    /    Positive values mean larger error    /    128 shared starts and 3 observer labels",color=GRAY,size=10)
    a,b,c = axes
    for ax,title in zip(axes,("A    Same histories over time","B    On-policy error decomposition","C    Same histories over 500 steps")):
        ax.set_title(title,loc="left",pad=21)
        ax.axvline(0,lw=.85,color=INK,zorder=2)
        ax.set_xlabel("Change in relative error",labelpad=9)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y",length=0,pad=7)
        ax.grid(axis="x",lw=.55)
    for ax in (a,b):
        ax.set_ylim(3.6,-.6)
        ax.text(0,1.026,"pH dynamics  ·  Contrast loss",color=GRAY,fontsize=8.2,transform=ax.transAxes)
    c.text(0,1.026,"Absolute error in field units",color=GRAY,fontsize=8.2,transform=c.transAxes)
    a.set_yticks(range(4),("Initial","1–19","20–99","100–499"))
    for j,window in enumerate(WINDOWS[:-1]):
        interval(a,grid["ph","contrast",window],"estimator",j,TEAL if j==0 else OCHRE)
    a.set_xticks([-.1,0,.1,.2,.3])
    a.set_xlim(-.14,.316)
    b.set_yticks(range(4),("Estimator","Numerator","Denominator","Total"))
    keys = ("estimator","history_numerator","history_denominator","delta_relative")
    for j,(key,color) in enumerate(zip(keys,(OCHRE,TEAL,BLUE,INK))):
        interval(b,grid["ph","contrast",WINDOWS[-1]],key,j,color,bar=True)
    b.set_xlim(-.825,.825)
    b.axhline(2.5,color=STROKE,lw=1)
    c.set_xlabel("Change in spatial RMS error",labelpad=9)
    c.set_yticks(range(8),[m+"   "+s for m in ("Linear","Free","pH","GRU") for s in ("S","C")])
    for j,(m,loss) in enumerate(product(MODELS,LOSSES)):
        interval(c,grid[m,loss,WINDOWS[-1]],"abs_estimator",j,(BLUE,TEAL)[j%2],("o","D")[j%2])
    c.set_ylim(7.6,-.6)
    c.set_xlim(-.012,.242)
    for y in (1.5,3.5,5.5):
        c.axhline(y,color=STROKE,lw=.75)
    fig.text(.038,.094,"A and C average the swap on the two fixed histories. In B, the history terms capture changes in absolute error and the reciprocal field norm.",color=GRAY,size=9)
    fig.text(.038,.049,"Bars show pointwise 95% crossed intervals from two datasets. S and C denote state and contrast training. Time starts at decision zero.",color=GRAY,size=9)
    save(fig,out,"ks_histories")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path,default=ROOT/"results/wave10_figures")
    args=p.parse_args()
    draw(args.results,args.out)
