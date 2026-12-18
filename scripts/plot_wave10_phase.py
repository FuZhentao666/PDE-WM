"""Descriptive phase sweeps and the frozen pure-increment prediction."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.plot_wave10_step import INK, TEAL, OCHRE, GRAY, STROKE, BLUE, RED, rows, save, style
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


def sources(results):
    a = results/"wave10_archive"
    law = json.loads((a/"phase_law"/"frozen.json").read_text(encoding="utf-8"))
    curves = {(v["environment"],v["jet"]):v for v in law["cases"] if v["horizon"]==500}
    seen = defaultdict(dict)
    for r in rows(a/"phase_replay"/"by_block.csv"):
        if r["split"] != "development" or r["rule"] != "frozen":
            continue
        e,j,d,ds = r["environment"],int(r["jet"]),int(r["displacement"]),int(r["dataset"])
        key = (e,j,d)
        if (ds in seen[key] or r["arm"]!=f"g{j+d}" or not 0<=j+d<=20 or r["n"]!="64" or
                float(r["failure"])!=0. or abs(float(r["prediction"])-harmonic(curves[e,j],d))>1.e-12):
            raise ValueError("Incorrect development sweep")
        seen[key][ds] = [1000*float(r["proxy"]),float(r["gain"]),float(r["prediction"]),1000*float(r["pure"])]
    if len(seen)!=84 or any(set(v)!={42,202709} for v in seen.values()):
        raise ValueError("Incomplete phase sweep")
    return curves,seen


def harmonic(curve,d):
    return -curve["k"]+curve["cos"]*np.cos(d*np.pi/8)+curve["sin"]*np.sin(d*np.pi/8)


def development(results,out):
    curves,seen = sources(results)
    style()
    fig,axes = plt.subplots(2,2,figsize=(13.25,8.2),sharex=True)
    fig.subplots_adjust(left=.089,right=.976,top=.796,bottom=.187,wspace=.165,hspace=.28)
    fig.text(.04,.939,"A three-cell shift separates the two flows",size=18,weight="bold")
    fig.text(.04,.891,"Development sweep   /   One frozen filter per flow   /   Two datasets × 64 starts   /   500 control periods",color=GRAY,size=10)
    palette = ((0,BLUE,"o"),(4,OCHRE,"s"))
    for i,(e,title) in enumerate((("jets","Jets"),("turb","Turb"))):
        curve = curves[e,0]
        for col,axis in enumerate(axes[i]):
            axis.set_title(f"{'ABCD'[2*i+col]}    {title}    ·    "+("Load proxy" if col==0 else "Realized gain"),
                           loc="left",pad=9)
            axis.grid(axis="y",color=STROKE,lw=.6)
            axis.set_xlim(-4.5,20.5)
            axis.set_xticks(np.arange(-4,21,2))
            axis.set_ylabel("Mean saving per step  × 1,000" if col==0 else "Mean pathwise gain (%)")
            for l in (0,16):
                axis.axvspan(l+curve["negative_root"],l+curve["positive_root"],color="#E2F3EF",zorder=-1,lw=0)
            axis.axhline(0.,color=INK,lw=.85)
            axis.axvline(3.,color=GRAY,lw=.85,ls=":",zorder=1)
            if not col:
                xs = np.linspace(-4.,20.,480)
                axis.plot(xs,harmonic(curve,xs)*1000,c=TEAL,lw=2.2,ls=(0,(4,1.7)),zorder=4)
                axis.set_ylim((-15.,5.85) if i==0 else (-17.,10.))
            else:
                axis.set_ylim((-69.,37.) if i==0 else (-18.,12.))
            for j,color,marker in palette:
                x = np.arange(-j,21-j)
                values = np.asarray([[seen[e,j,d][ds][col] for ds in (42,202709)] for d in x])
                pos = x+(.075 if j else -.075)
                axis.vlines(pos,values[:,0],values[:,1],color=color,alpha=.45,lw=1.05)
                for y in values.T:
                    axis.scatter(pos,y,color=color,marker="_",s=13,lw=1,alpha=.65)
                axis.plot(pos,values.mean(1),c=color,marker=marker,ms=4,lw=1.05,mec="white",mew=.42,zorder=3)
            if i:
                axis.set_xlabel("Array displacement from actuator shift (cells)")
            if col:
                pair = [np.mean([seen[e,j,3][ds][1] for ds in (42,202709)]) for j in (0,4)]
                axis.text(.5,.93,"At +3 cells    "+(" / ".join(f"{v:+.2f}%" for v in pair)),
                          transform=axis.transAxes,ha="center",va="top",size=9,color=INK,weight="medium")
            else:
                axis.text(.5,.93,f"Predicted crossing   {curve['positive_root']:.3f} cells",
                          transform=axis.transAxes,ha="center",va="top",size=9,color=TEAL,weight="medium")
    handles = [Line2D([],[],c=c,marker=m,ms=4.3,lw=1.1,label=f"Actuator shift {j}") for j,c,m in palette]
    handles += [Line2D([],[],c=TEAL,lw=2,ls="--",label="Pure-input prediction"),
                Patch(color="#E2F3EF",label="Positive predicted proxy")]
    fig.legend(handles=handles,ncol=4,frameon=False,loc="lower center",bbox_to_anchor=(.5,.065),fontsize=9.5)
    fig.text(.041,.039,"Dots and squares show means, with narrow whiskers spanning the two datasets. The phases share paths. The shaded intervals predict only the proxy sign.",
             size=8.8,color=GRAY)
    save(fig,out,"phase_development")
    a = np.array([list(v.values()) for v in seen.values()])
    b = a.mean(1)
    print("Sign matches of prediction vs gain, proxy vs gain and prediction vs individual dataset gains",
          int((b[:,2]*b[:,1]>0).sum()),int((b[:,0]*b[:,1]>0).sum()),int((a[:,:,2]*a[:,:,1]>0).sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=ROOT/"results")
    ap.add_argument("--out",type=Path,default=ROOT/"results/wave10_figures")
    args = ap.parse_args()
    development(args.results,args.out)
