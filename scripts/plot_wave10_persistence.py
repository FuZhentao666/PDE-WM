"""Display all 72 H500 cells, retaining withheld gains in the figure."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.plot_wave10_step import INK, GRAY, rows, save, style
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

CLOCKS=(1,2,4)
CASES=("stationary","phase","amplitude","joint")
ARMS=("zero","contrast","state","direct","fir","load_filter")
DISPLAY=("Zero","Contrast","State","Direct","FIR","Load filter")
METRICS=("numerical","physical","gain")
STARTS=8192


def data(folder):
    grid={}
    for r in rows(folder/"policy.csv"):
        k=r["metric"]
        if r["horizon"]!="500" or k not in METRICS:
            continue
        key=(k,r["arm"],r["cell"],int(r["refine"]))
        if key in grid or int(r["blocks"])!=32:
            raise ValueError("Incomplete or repeated transfer cell")
        if int(r["missing_blocks"]):
            if k!="gain" or r["mean"]:
                raise ValueError("A missing gain cannot have a point estimate")
            z=np.nan
        else:
            z=float(r["mean"])
            if not np.isfinite(z):
                raise ValueError("Nonfinite entry")
            if k!="gain":
                z*=STARTS
                if abs(z-round(z))>1.e-7 or not 0<=z<=STARTS:
                    raise ValueError("Wrong event denominator")
        grid[key]=z
    if len(grid)!=216:
        raise ValueError("Missing transfer cell")
    return np.array([[[grid[k,a,x,i] for x in CASES for i in CLOCKS] for a in ARMS] for k in METRICS])


def label(x):
    if np.isnan(x):
        return "NA"
    if abs(x)<.005:
        return "0"
    return f"{x:+.2f}" if abs(x)<10 else f"{x:+.1f}" if abs(x)<100 else f"{x:+.0f}" if abs(x)<10000 else f"{x:+.0e}"


def draw(results,out):
    style()
    tables=data(results/"wave10_archive/persistence")
    alarm=LinearSegmentedColormap.from_list("alarm",["#f4f7fa","#f2c593","#b55218","#721329"])
    gain=LinearSegmentedColormap.from_list("effect",["#99334a","#f8e2df","#f5f8fb","#cae7de","#056661"])
    gain.set_bad("#e2e7eb")
    fig,axes=plt.subplots(3,1,figsize=(10.2,8.95))
    fig.subplots_adjust(top=.804,left=.125,right=.978,bottom=.101,hspace=.38)
    fig.text(.037,.956,"Original Jets under persistent and switching loads",fontsize=16,weight="bold")
    fig.text(.037,.921,"Each cell follows 8,192 paired starts for 500 decisions. All three step sizes use the same control period.",color=GRAY,fontsize=10)
    for j,case in enumerate(("Stationary","Phase jumps","Amplitude jumps","Joint jumps")):
        x=.125+.853*(j+.5)/4
        fig.text(x,.883,case,fontsize=10.5,weight="bold",ha="center")
        for i,k in enumerate(("dt","dt / 2","dt / 4")):
            fig.text(x+(i-1)*.853/12,.856,k,fontsize=9,ha="center",color=GRAY)
    titles=("A   Numerical failure, count","B   Physical alarm, count","C   Mean gain over the untreated trajectory, %")
    for j,(ax,table) in enumerate(zip(axes,tables)):
        if j<2:
            level=np.log1p(table)/np.log1p(STARTS)
        else:
            level=.5+.5*np.sign(table)*np.minimum(1.,np.log1p(np.abs(table))/np.log1p(100))
        ax.imshow(level,cmap=alarm if j<2 else gain,vmin=0,vmax=1,aspect="auto",interpolation="nearest")
        ax.set_yticks(range(len(ARMS)),DISPLAY)
        ax.set_xticks([])
        ax.tick_params(length=0,pad=9)
        if j==0:
            ax.text(0,1.046,titles[j],transform=ax.transAxes,fontsize=9.5,weight="bold",va="bottom")
        else:
            ax.text(0,1.075,titles[j],transform=ax.transAxes,fontsize=10,weight="bold",va="bottom")
        for spine in ax.spines.values():
            spine.set_visible(False)
        for line in range(1,12):
            ax.axvline(line-.5,lw=2.6 if line%3==0 else .7,color="white")
        for line in range(1,6):
            ax.axhline(line-.5,lw=.7,color="white")
        for (r,c),v in np.ndenumerate(table):
            u=level[r,c]
            dark=u>.64 if j<2 else u<.14 or u>.87
            ax.text(c,r,str(round(v)) if j<2 else label(v),ha="center",va="center",
                    color="white" if dark else GRAY if np.isnan(v) else INK,fontsize=8.4)
    fig.text(.037,.053,"NA means a cost or reference was invalid. All starts remain in the two event counts. Physical alarms include energy excursions.",fontsize=8.8)
    fig.text(.037,.030,"Shading uses log(1 + magnitude), saturated at 100% for gains. The load filter also changes the feedback law and scale.",fontsize=8.8,color=GRAY)
    save(fig,out,"persistence")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path,default=ROOT/"results/wave10_figures")
    a=p.parse_args()
    draw(a.results,a.out)
