"""Global ratio certificate and a sampled physical-space single-probe shear replay."""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import ratio
from scripts.plot_wave10_step import INK,TEAL,OCHRE,GRAY,STROKE,style,save


def plant():
    k=np.array([1,106])
    nu=1./250000
    b=np.array([-.2,np.sqrt(.96)])
    decay=nu*k**2
    a=np.exp(-decay)
    w=np.array([b[1],-b[0]])
    x0=w*(-np.expm1(-2*decay))/(-np.expm1(-1000*decay))/a
    return k,nu,b,x0/np.linalg.norm(x0)


def spatial(grid,horizon=3000,fee=.01):
    k,nu,b,initial=plant()
    if grid<=2*max(k):
        raise ValueError("Grid cannot represent both frequencies")
    # A shear is independent of the other periodic coordinate. Its advective
    # term vanishes identically. Advance the entire sampled profile by FFT.
    y=np.arange(grid)*(2*np.pi/grid)
    phases=np.arcsin(b*np.exp(-nu*k*k))
    phi=np.sqrt(2.)*np.sin(k[:,None]*y[None,:]+phases[:,None])
    intensity=nu*k*k
    drive=(b*intensity/(-np.expm1(-intensity)))@phi
    symbol=nu*np.arange(grid//2+1,dtype=float)**2
    decay=np.exp(-symbol)
    integral=np.ones_like(symbol)
    integral[1:]=-np.expm1(-symbol[1:])/symbol[1:]
    response=np.fft.rfft(drive)*integral
    fields=np.tile(initial@phi,(2,1))
    total=np.zeros(2)
    local=0.
    rows=[]
    scale=np.sqrt(2.)*(1+2*fee)
    for t in range(1,horizon+1):
        cmd=-fields[1,0]/scale
        hats=np.fft.rfft(fields)*decay
        free=np.fft.irfft(hats[1],n=grid)
        hats[1]+=cmd*response
        fields=np.fft.irfft(hats,n=grid)
        charges=.5*np.mean(fields**2,axis=1)
        charges[1]+=fee*cmd**2
        gain=.5*np.mean(free**2)-charges[1]
        if abs(gain-(.5+fee)*cmd**2)>2.e-11:
            raise ArithmeticError("One-point action disagrees with physical energy difference")
        total+=charges
        local+=gain
        rows.append((t,total[0],total[1],cmd,local,100*(total[1]-total[0])/total[0]))
    return np.array(rows)


def draw(out,trace,certificate):
    style()
    fig,(a,b)=plt.subplots(1,2,figsize=(11.25,4.6))
    fig.subplots_adjust(left=.083,right=.975,wspace=.32,top=.73,bottom=.225)
    fig.text(.034,.91,"How much can exact one-step control cost?",weight="bold",fontsize=15)
    fig.text(.034,.845,"Unforced viscous shear    /    one actuator    /    one aligned probe    /    one fixed initial state and policy in A",
             color=GRAY,fontsize=9)
    cap=float(certificate["supremum_excess_pct"][1])
    a.set_title("A    One fixed plant and initial state",loc="left",pad=10)
    a.set_xscale("log")
    a.set_xticks([1,10,100,500,3000],labels=[1,10,100,500,"3,000"])
    a.set_ylim(-100,40)
    a.set_xlim(1,3000)
    a.set_yticks([-100,-75,-50,-25,0,25])
    a.grid(axis="y")
    a.axhline(0,color=INK,lw=.75)
    a.axhline(cap,color=OCHRE,ls="--",lw=1.2)
    a.plot(trace[:,0],trace[:,-1],color=TEAL,lw=2.)
    a.fill_between(trace[:,0],trace[:,-1],where=trace[:,-1]>0,color="#f4d8bc",alpha=.9)
    a.text(1.4,32,"Uniform bound",fontsize=8.4,color=OCHRE)
    a.text(1.4,5,"Higher cost",color=OCHRE,fontsize=8.6)
    a.text(1.4,-13,"Lower cost",color=TEAL,fontsize=8.6)
    a.scatter([500],[trace[499,-1]],s=31,facecolor=OCHRE,edgecolor="white",lw=.7,zorder=4)
    a.annotate("+26.24% at 500",(500,trace[499,-1]),xytext=(35,14),ha="center",color=OCHRE,
               arrowprops={"arrowstyle":"-","color":OCHRE},weight="bold",fontsize=8.7)
    a.set_xlabel("Scoring horizon  H")
    a.set_ylabel("Excess over untreated cost  (%)")
    b.set_title("B    Approaching the bound with two modes",loc="left",pad=10)
    x=[r["n"] for r in certificate["heat"][:8]]
    y=[float(r["excess_pct_above"]) for r in certificate["heat"][:8]]
    b.set_xscale("log")
    b.grid(axis="y")
    b.axhline(cap,color=OCHRE,ls="--",lw=1.2)
    b.scatter(x,y,s=31,color=TEAL,edgecolor="white",lw=.7,zorder=3)
    b.plot(x,y,color=TEAL,lw=1.2)
    b.text(5,30.7,"Supremum   29.84256%",weight="bold",fontsize=8.6,color=OCHRE)
    b.set_ylim(10,33)
    b.set_yticks([10,15,20,25,30])
    b.set_xlim(2.5,1300)
    b.set_xticks([3,8,16,32,100,1000],labels=[3,8,16,32,100,"1,000"])
    b.set_ylabel("Certified lower bound on excess  (%)")
    b.set_xlabel(r"Family index  $n$     ($H=n^4$)")
    b.text(24,17,"Each point changes the plant,\ninitial state and scoring horizon.",fontsize=8.5)
    fig.text(.034,.05,"A uses modes 1 and 106 and spatial integration of the heat equation. B gives analytical bounds. Neither panel uses fitted models.",color=GRAY,fontsize=8.5)
    save(fig,out,"ratio")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    args=p.parse_args()
    d=args.results/"wave10_archive/theory"
    d.mkdir(parents=True,exist_ok=True)
    report=ratio.verify()
    x,y=(spatial(grid) for grid in (256,512))
    ratio.check(np.max(np.abs(x-y))<2.e-8 and abs(x[499,-1]-float(report["h500_excess_pct"][0]))<1.e-8,
                "Grid or exact certificate discrepancy")
    ratio.check(np.max(x[:,-1])<float(report["supremum_excess_pct"][0]) and
                np.abs(x[:,3]).max()<1,"Unexpected upper bound")
    report["spatial"]=dict(grids=[256,512],periods=len(x),matching_abs_tol=2.e-8,
                           h500_absolute_tolerance_excess_pct=1.e-8)
    (d/"ratio.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    with (d/"ratio.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(("horizon","untreated","greedy","command","local","excess_pct"))
        w.writerows((int(r[0]),*r[1:]) for r in y)
    draw(args.results/"wave10_figures",y,report)
    print("Spatial and exact agreement at 500",report["h500_excess_pct"])


if __name__=="__main__":
    main()
