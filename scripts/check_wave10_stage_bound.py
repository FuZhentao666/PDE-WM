"""Exact pulse arithmetic, a full spatial check and a figure for the shear counterexample."""
from __future__ import annotations

import argparse
import json
from fractions import Fraction as F
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm.wave10_stage_bound import all_impulses,continuation,envelope,shear_values,simulate_shear
from scripts.plot_wave10_step import INK,GRAY,TEAL,BLUE,OCHRE,RED,STROKE,style,save
import matplotlib.pyplot as plt


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def data():
    A = np.diag([.5,1./16])
    M,g = continuation(np.stack([A,A]),np.zeros((2,2)))
    return M[0],g[0],np.full(2,.04),.01*.04**2,np.linalg.norm([1.,-1.1])


def verify():
    import torch
    u = F(1,25)
    q = (F(1,2),F(1,16))
    x = z = (F(2),F(-88,5))
    cost = F(0)
    checkpoints = []
    for t in range(1,501):
        pulse = u if t==1 else F(0)
        z = tuple(a*old for a,old in zip(q,z))
        free = tuple(a*old for a,old in zip(q,x))
        x = tuple(v+pulse for v in free)
        energy = lambda w: sum(y*y for y in w)/2
        trial = energy(x)+pulse**2/100
        require(trial<=energy(free),"Local loss")
        require((trial>energy(z))==(t>=2),"Wrong modal order")
        cost += trial-energy(z)
        require(cost==shear_values(t)[1],"Different analytic and exact costs")
        if t in (1,2,3,5,10,20,50,100,200,500):
            checkpoints.append(dict(period=t,controlled=float(trial),zero=float(energy(z)),
                                    local_saving=float(energy(free)-trial),cumulative_excess=float(cost)))
    exact = [float(v) for v in shear_values(2)]
    M,g,d,e,radius = data()
    v,y = envelope(M,g,d,e,radius,-exact[0])
    require(abs(v-exact[1])<1.e-14 and np.linalg.norm(y-[1.,-1.1])<1.e-13,
            "The analytic pulse must attain its ball bound")
    oblique = all_impulses(M,g,d[:,None])
    aligned = all_impulses(M,g,np.array([[1.],[0.]]))
    require(aligned["passes"] and not oblique["passes"],"Wrong actuator classification")
    comparison = []
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for grid in (24,48):
            error = 1.
            for count in (64,128,256):
                pair = simulate_shear(grid,count)
                margin = float(np.max(np.abs(np.array(pair)-exact)))
                require(pair[0]<0<pair[1] and margin<min(5.e-9,.1*error),"Inconsistent PDE refinement")
                error = margin
                comparison.append(dict(grid=grid,cutoff=min(10,grid//4),substeps=count,
                                       first=pair[0],first_two=pair[1],absolute_error=error))
    finally:
        torch.set_num_threads(old)
    return dict(exact_first=str(shear_values(1)[0]),exact_two=str(shear_values(2)[1]),
                analytic=checkpoints,grids=comparison,one_frequency=aligned,two_frequencies=oblique,
                max_excess=v,attaining_state=y.tolist())


def draw(out):
    style()
    fig,axes=plt.subplots(1,3,figsize=(12.1,4.8),gridspec_kw={"width_ratios":[1.,1.,1.15]})
    fig.subplots_adjust(left=.062,right=.975,top=.694,bottom=.23,wspace=.295)
    fig.text(.033,.898,"One pulse, two decay rates",fontsize=17,weight="bold")
    fig.text(.034,.824,"Exact viscous shear flow on a periodic domain. A scalar command acts only in period 1. No background forcing. Costs are scaled by 1,000.",
             color=GRAY,fontsize=10)
    for ax,title in zip(axes,("A    Change in field cost","B    Cumulative cost excess","C    Sharp two-period bound")):
        ax.set_title(title,loc="left",pad=12)
        ax.grid(axis="y")
        ax.axhline(0,lw=.95,color=INK)
    ax=axes[0]
    t=np.arange(1,5)
    ax.bar(t-.15,40.8*(.25**(t-1)),width=.29,color=OCHRE,label="Slow mode")
    ax.bar(t+.15,-43.2*((1./256)**(t-1)),width=.29,color=BLUE,label="Fast mode")
    ax.set_xticks(t)
    ax.set_xlabel("Period")
    ax.set_ylabel("Extra cost × 1,000")
    ax.set_ylim(-51,52)
    ax.legend(frameon=False,loc="lower right",fontsize=8.6)
    ax=axes[1]
    t=np.arange(1,7)
    cumulative=np.array([float(shear_values(int(k))[1]) for k in t])*1000
    ax.plot(t,cumulative,lw=1.4,color=INK)
    ax.scatter(t,cumulative,s=32,color=[TEAL]+5*[RED],edgecolor="white",zorder=4)
    ax.text(1.25,-2.88,"−2.384",color=TEAL,weight="bold")
    ax.text(2.24,6.22,"+7.647",color=RED,weight="bold")
    ax.set_ylim(-4,13)
    ax.set_xticks(t)
    ax.set_xlabel("Horizon")
    ax=axes[2]
    a=data()
    thresholds=np.linspace(0,.018,140)
    hi=np.array([envelope(*a,m)[0] for m in thresholds])
    at=thresholds*1000
    ax.plot(at,1000*hi,color=INK,lw=1.6)
    ax.fill_between(at,0,1000*hi,where=hi>=0,interpolate=True,color=RED,alpha=.14)
    ax.fill_between(at,0,1000*hi,where=hi<=0,interpolate=True,color=TEAL,alpha=.17)
    ax.scatter([2.384],[7.64725],s=45,color=RED,edgecolor="white",zorder=5)
    ax.annotate("Pulse in A and B",xy=(2.384,7.64725),xytext=(6.,8.5),fontsize=8.7,
                arrowprops=dict(arrowstyle="-",color=GRAY))
    ax.text(1.0,1.6,"Loss possible",color=RED,size=8.5)
    ax.text(13.05,-3.15,"No loss",color=TEAL,size=8.5)
    ax.set_ylim(-11,12)
    ax.set_xlim(0,18)
    ax.set_xlabel("Required first-period saving × 1,000")
    fig.text(.034,.061,"Positive excess means the pulse costs more than zero. The bound holds the actuator, pulse and untreated successor norm limit fixed.",
             color=GRAY,size=9.3)
    save(fig,out,"stage_bound")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    root=p.parse_args().results
    check=verify()
    out=root/"wave10_archive/theory"
    out.mkdir(exist_ok=True,parents=True)
    (out/"stage_bound.json").write_bytes((json.dumps(check,indent=2,allow_nan=False)+"\n").encode())
    draw(root/"wave10_figures")
    print("Strict local saving, horizon-two excess, analytic validation",check["exact_first"],check["exact_two"],
          len(check["grids"]))


if __name__=="__main__":
    main()
