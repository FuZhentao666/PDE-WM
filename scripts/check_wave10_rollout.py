"""Test finite zero continuations on a steady shear in exact and spatial coordinates."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import rollout
from scripts.plot_wave10_step import INK,TEAL,GRAY,OCHRE,BLUE,RED,STROKE,save,style
import matplotlib.pyplot as plt

check=rollout.check


def system(N,c):
    r,s=1-2/N,2*math.sqrt(N-2)/N
    A=np.array([[r,-s],[s,r]])
    z=np.array([1.,c/math.sqrt(N-2)])/3
    return A,z,z-A@z


def cost(x):
    return .5*np.sum(np.square(x),axis=-1)


def advance(N,H,c):
    A,z,f=system(N,c)
    x=z.copy()
    records=[]
    for _ in range(H):
        y=A@x+f
        u=-y[0]/1.02
        x=y+np.array([u,0.])
        records.append([*x,u,*y])
    raw=np.asarray(records)
    X,command,Y=raw[:,:2],raw[:,2],raw[:,3:]
    paid=cost(X)+.01*command**2
    ref=np.full(H,cost(z))
    # At each recorded pre-decision state compare two pulses, then keep both controls at zero.
    delta=np.zeros((H,H))
    deriv=np.zeros_like(delta)
    zero,pulse=Y.copy(),X.copy()
    action=np.column_stack((command,np.zeros(H)))
    for j in range(H):
        n=H-j
        delta[:n,j]=cost(zero[:n])-cost(pulse[:n])
        deriv[:n,j]=-(pulse[:n]*action[:n]).sum(1)
        pulse=pulse@A.T+f
        zero=zero@A.T+f
        action=action@A.T
    delta[:,0]-=.01*command**2
    deriv[:,0]-=.02*command**2
    check(abs(deriv[:,0]).max()<2.e-15,"Not greedy")
    deriv[:,0]=0.
    # Sum down anti-diagonals. For m=H every column of the realized cost must be recovered.
    per_stage=np.array([delta[np.arange(t+1),t-np.arange(t+1)].sum() for t in range(H)])
    check(np.max(abs(per_stage-(ref-paid)))<5.e-10,"Failure of the full continuation identity")
    return X,Y,command,paid,ref,delta,deriv


def physical(N,H,c,grid,steps,follow=32):
    """Independent FFT grid. Build every branch as a real field, then integrate with RK4."""
    check(1<=follow<=H and grid%2==0 and grid>=8 and steps>0,"Wrong simulation size")
    A,z,f=system(N,c)
    eigen=complex(A[0,0],A[1,0])
    rate=np.log(eigen)
    unit=rate/np.expm1(rate)
    wavenumber=np.fft.rfftfreq(grid,1/grid)
    symbol=rate.real*wavenumber**2-1j*rate.imag*wavenumber
    symbol[-1]=symbol[-1].real
    y=np.arange(grid)*(2*np.pi/grid)-rate.imag
    def field(value):
        return math.sqrt(2)*(value.real*np.cos(y)+value.imag*np.sin(y))
    def energy(array):
        return .5*np.mean(array**2,axis=-1)
    def move(v,load):
        def rhs(a):
            return (np.fft.irfft(np.fft.rfft(a)*symbol,n=grid)+load)/steps
        for j in range(steps):
            k1=rhs(v)
            k2=rhs(v+k1/2)
            k3=rhs(v+k2/2)
            k4=rhs(v+k3)
            v=v+(k1+2*k2+2*k3+k4)/6
        return v
    drive=field(unit*complex(*f))
    actuator=field(unit)
    uncontrolled=active=field(complex(*z))
    data=[]
    branches=[]
    for t in range(H):
        # A single shifted probe and the known steady cosine load.
        u=-(abs(eigen)*active[0]/math.sqrt(2)+f[0])/1.02
        uncontrolled,alternative,active=move(np.stack([uncontrolled,active,active]),
                                            np.stack([drive,drive,drive+u*actuator]))
        branches.append(np.stack([alternative,active]))
        data.append([u,energy(uncontrolled),energy(active)+.01*u*u])
    base=np.asarray(data)
    paths=np.asarray(branches)
    savings=np.zeros((H,follow))
    for j in range(follow):
        if j:
            paths=move(paths[:-1],drive)
        savings[:H-j,j]=energy(paths[:,0])-energy(paths[:,1])
    savings[:,0]-=.01*base[:,0]**2
    return base,savings


def validate(N,H,c,fields):
    cert,exact,tests=rollout.verify(N,H,c)
    X,Y,U,paid,ref,delta,deriv=advance(N,H,c)
    from_integer=np.array([[x/d/3,y/d/(3*math.sqrt(N-2)),u/d/3] for _,x,y,u,d,*_ in exact])
    check(np.allclose(np.column_stack((X,U)),from_integer,rtol=2.e-11,atol=2.e-11),"State disagrees")
    cumulative=np.cumsum(delta,axis=1)
    slope=np.cumsum(deriv,axis=1)
    advantages=np.sum(cumulative,axis=0)
    ratio=paid.cumsum()/ref.cumsum()
    check(abs(ratio[-1]-float(cert["ratio"][0]))<1.e-9,"Wrong terminal ratio")
    check(np.max(abs(U))<2/3,"Unexpected action magnitude")
    for row in tests:
        m,n,*_=row
        j=m-1
        for i,(v,positive) in enumerate(((delta,True),(deriv,False),(cumulative,True),(slope,False))):
            vector=v[:n,j]
            good=vector>0 if positive else vector>=0
            first=None if good.all() else int(np.where(~good)[0][0])+1
            check(good.sum()==row[i+2] and first==row[i+6],f"Wrong sign at length {m}, criterion {i}")
    if fields:
        for grid in (16,32):
            for steps in (4,8,16,32):
                trace,gaps=physical(N,H,c,grid,steps)
                a,b,d=trace.T
                errors=(abs(U-a).max(),abs(ratio-d.cumsum()/b.cumsum()).max(),
                        abs(delta[:,:gaps.shape[1]]-gaps).max())
                check(max(errors)<1.e-5,"Grid discrepancy")
                if steps==32:
                    check(max(errors)<1.e-9,"Grid refinement discrepancy")
                    check(np.array_equal(delta[:,:gaps.shape[1]]>0,gaps>0) and
                          np.array_equal(cumulative[:,:gaps.shape[1]]>0,gaps.cumsum(1)>0),
                          "Grid changed an observed sign")
                print("Steady sine label, grid, substeps, errors",c,grid,steps,*errors)
    costs=[(c,j+1,U[j],*X[j],paid[j],ref[j],delta[j,0],ratio[j]) for j in range(H)]
    windows=[(c,*row,advantages[j],np.min(cumulative[:,j]),ref.sum()-paid.sum()-advantages[j])
             for j,row in enumerate(tests)]
    return cert,costs,windows,ratio,delta


def draw(dest,windows,ratio,gaps):
    style()
    fig,axes=plt.subplots(1,3,figsize=(12.5,5.25))
    fig.subplots_adjust(left=.069,right=.967,bottom=.274,top=.729,wspace=.35)
    fig.text(.035,.91,"Local savings can survive a long look ahead",size=17,weight="bold")
    fig.text(.036,.846,"Each comparison starts on the same feedback trajectory. A pulse is followed by zero in every subsequent period.",
             color=GRAY,fontsize=10)
    H=len(ratio)
    t=np.arange(1,H+1)
    a,b,d=axes
    for ax in axes:
        ax.grid(axis="y")
    def label(ax,title,units):
        ax.set_title(title,loc="left",fontsize=10.7,pad=24)
        ax.text(0,1.035,units,color=GRAY,size=8.9,transform=ax.transAxes)
    label(a,"A   Tests of one action","Share of eligible decisions with lower cost (%)")
    trials=np.array([w[2] for w in windows])
    for idx,color in ((3,TEAL),(5,BLUE)):
        rate=100*np.array([w[idx] for w in windows])/trials
        a.plot(t[:55],rate[:55],lw=2,color=color)
    a.set(xlim=(1,55),ylim=(-3,107),xticks=[1,10,20,30,40,50],yticks=[0,25,50,75,100],
          xlabel="Length m of zero continuation including pulse")
    a.annotate("Period m only",xy=(24,55),xytext=(1.9,25),color=TEAL,fontsize=8.7,
               arrowprops={"arrowstyle":"-","color":TEAL})
    a.annotate("Sum through m",xy=(34,85),xytext=(28,102),color=BLUE,fontsize=8.7,
               arrowprops={"arrowstyle":"-","color":BLUE})
    a.scatter([18,28],[100,100],s=17,c=[TEAL,BLUE],zorder=4)
    for x,k in ((18,TEAL),(28,BLUE)):
        a.text(x-1.3,91,str(x),ha="center",color=k,weight="bold",size=8.5)
    label(b,"B   Accumulated comparisons","Sum of pulse advantages (cost units)")
    gain=np.array([w[-3] for w in windows])
    b.axhline(0.,color=INK,lw=.8)
    b.plot(t,gain,lw=1.7,color=BLUE)
    b.set(xlim=(1,500),xticks=[1,100,200,300,400,500],ylim=(-4760,1630),
          yticks=[-4000,-3000,-2000,-1000,0,1000],xlabel="Length m, shortened at decision 500")
    b.axhline(gain[-1],color=OCHRE,lw=1,ls="--")
    b.text(5,-4110,"Full comparison    −4,317",size=8.7,color=OCHRE,weight="bold")
    b.scatter([18],[gain[17]],s=17,color=BLUE,zorder=4)
    b.text(90,927,"m = 18    +1,040",size=8.7,color=BLUE,weight="bold")
    label(d,"C   Actual feedback","Cumulative cost divided by untreated cost")
    d.plot(t,ratio,lw=1.9,color=OCHRE)
    d.axhline(1.,color=INK,lw=.9,ls="--")
    d.set(xlim=(1,500),ylim=(.103,118),yscale="log",xticks=[1,100,200,300,400,500],
          yticks=[.1,1,10,100],yticklabels=["0.1","1","10","100"],xlabel="Number of executed decisions")
    d.annotate("Loss from 48",xy=(48,ratio[47]),xytext=(100,.37),color=OCHRE,fontsize=9,
               arrowprops={"arrowstyle":"-","color":OCHRE})
    d.scatter([500],ratio[-1:],color=OCHRE,s=20,zorder=4,clip_on=False)
    d.text(489,29,"76.36×",ha="right",color=OCHRE,weight="bold",size=9)
    fig.text(.035,.116,"All pulses lower every individual charge through 18 periods and the sum through 28. Panel A includes only decisions with the full comparison available.",
             color=GRAY,fontsize=9)
    fig.text(.035,.062,"Panel B includes all 500 pulses, shortening each comparison at the end. Only the full comparison necessarily recovers the realized saving.",
             color=GRAY,fontsize=9)
    check(abs(gain[-1]-gaps.sum())<1.e-8,"Wrong plotted totals")
    save(fig,dest,"rollout")


def main(root):
    folder=root/"wave10_archive/theory"
    folder.mkdir(parents=True,exist_ok=True)
    proofs=[]
    path,choices=[],[]
    for c in (23,-1):
        cert,costs,windows,ratio,delta=validate(500,500,c,True)
        proofs.append(cert)
        path.extend(costs)
        choices.extend(windows)
        if c==23:
            draw(root/"wave10_figures",windows,ratio,delta)
    doc=dict(cases=proofs,grids=[16,32],substeps=[4,8,16,32],grid_sign_lengths=32)
    (folder/"rollout.json").write_bytes((json.dumps(doc,indent=2,allow_nan=False)+"\n").encode())
    for name,cols,data in (("rollout_paths","c period command cosine sine paid reference immediate ratio",path),
           ("rollout_windows","c window available stage_cheaper stage_monotone sum_cheaper sum_monotone "
            "stage_exception stage_slope_exception sum_exception sum_slope_exception "
            "total_advantage minimum_advantage remainder",choices)):
        with (folder/(name+".csv")).open("w",encoding="utf-8",newline="") as f:
            out=csv.writer(f,lineterminator="\n")
            out.writerow(cols.split())
            out.writerows(data)
    print("Exact pulse comparisons",sum(c["comparisons"] for c in proofs))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    main(parser.parse_args().results)
