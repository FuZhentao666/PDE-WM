"""Separate the all-settings sign criterion from a single affine response example."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plot_wave10_step import INK, BLUE, GRAY, TEAL, RED, OCHRE, STROKE, save, style, rows
from scripts.wave10_drive_curves import witness

import matplotlib.pyplot as plt
import numpy as np


def subset(folder, table):
    return [r for r in rows(folder/(table+".csv")) if r["env"]=="turb" and r["scheme"]=="fine"
            and r["policy"]=="contrast_veto" and r["endpoint"]=="paid"]


def draw(folder):
    groups = {r["timing"]: r for r in subset(folder, "truth")}
    records = [r for r in subset(folder, "amplitudes") if r["timing"]=="strict" and r["viscosity"]=="1"]
    if len(records)!=1 or int(records[0]["interior_only"])!=1 or set(groups)!={"first","strict","50"}:
        raise ValueError("Changed example count or clock")
    gap, tol, zeros, peak = witness(folder)
    style()
    fig, (a,b) = plt.subplots(1,2,figsize=(11.5,4.85),gridspec_kw={"width_ratios":[.94,1.12]})
    fig.subplots_adjust(left=.108,right=.972,bottom=.238,top=.732,wspace=.36)
    fig.text(.033,.92,"When does the external drive determine the sign?",size=16,weight="bold")
    fig.text(.034,.838,"Turb   /   C with a veto   /   Cutoff 42, half step   /   One-period comparisons after the original experiments",
             size=10,color=GRAY)
    a.set_title("A   All four settings of advection and viscosity",loc="left",pad=13)
    labels = ("First excess","First with loss","Decision 50")
    for i, key in enumerate(("first","strict","50")):
        r = groups[key]
        if r["assigned"]!="2048" or r["missing"]!="0" or r["ambiguous"]!="0":
            raise ValueError("Missing sign")
        frac = int(r["F_determines"])/2048
        lo, hi = [float(r["F_determines_"+k]) for k in ("lo","hi")]
        a.barh(i,100*frac,color=TEAL,height=.4)
        a.plot([100*lo,100*hi],[i,i],lw=2,c=INK,marker="|",ms=7,zorder=3)
        a.text(100*hi+2.5,i,f"{int(r['F_determines']):,}",weight="bold",size=9,va="center")
    a.set_xlim(0,103)
    a.set_ylim(2.45,-.52)
    a.set_yticks(range(3),labels)
    a.set_xlabel("Share of all 2,048 starts (%)")
    a.tick_params(axis="y",length=0,pad=5)
    a.grid(axis="x")
    fig.text(.045,.056,"Positive with the drive and negative without it in every setting.\nIntervals resample 32 blocks. Labels give counts.",color=GRAY,fontsize=8.4)
    b.set_title("B   Two switches on one path without advection",loc="left",pad=13)
    b.axhline(0,c=INK,lw=.8)
    b.grid(axis="y")
    x = np.sort(np.r_[np.linspace(0.,1.,401),zeros,peak])
    raw = ((1-x[:,None])*gap[0]+x[:,None]*gap[1])*1000.
    g = raw.min(1)
    b.plot(x,raw[:,0],"--",c=BLUE,lw=1.35)
    b.plot(x,raw[:,1],"--",c=OCHRE,lw=1.35)
    b.plot(x,g,color=INK,lw=2.45)
    b.fill_between(x,0,g,where=g>=0,color=RED,alpha=.25)
    b.scatter(zeros,[0,0],s=30,c=RED,edgecolor="white",lw=.5,zorder=4)
    b.text(.585,.89,"Local zero",c=BLUE,weight="bold",fontsize=9)
    b.text(.031,.655,"Proposal",c=OCHRE,weight="bold",fontsize=9)
    b.text(.55,-.55,"Lower charge",c=INK,weight="bold",fontsize=9)
    for i, root in enumerate(zeros):
        b.text(root+(-.025 if not i else .025),.078,f"{root:.3f}",size=8,color=RED,
               ha="left" if i else "right",weight="bold")
    b.set(xlim=(0,1),ylim=(-.755,1.3),xlabel="Fraction of original drive retained",
          ylabel="Excess over untreated charge (× 1,000)")
    fig.text(.571,.056,"One of 1,413 selected pairs has a positive interior with two negative\nendpoints. The difference due to veto tolerance is below plotting scale.",
             color=GRAY,fontsize=8.4)
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT/"results")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    save(draw(a.results/"wave10_archive/crossing"), a.out or a.results/"wave10_figures", "drive_switches")
