"""Check the one-period information comparison on sampled fields and certify all reported bounds."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import earlier as cert
from scripts.plot_wave10_step import GRAY,INK,OCHRE,TEAL,plt,save,style

NOISE=(0.,.1,.25,.4,.5)
GRIDS=(2048,4096)
ABS_TOL=1.e-13


def plant():
    """Orthogonal coordinates in L2 with normalized area on the torus."""
    rate=-np.log1p(-1.e-5)*np.array([1.,750.**2])
    b=np.array([480.,6391.])/6409.
    e=np.array([b[1],-b[0]])
    free=e/1280.-9*b/2560.
    return rate,b,free*np.exp(rate)


def spatial(grid,horizon=500,probs=NOISE):
    """Propagate fields by FFT. The policy uses only one point at times 1 and 2."""
    if grid<=1500 or horizon<2 or not probs or not all(0<=p<=.5 for p in probs):
        raise ValueError("Invalid sensor or grid experiment")
    rate,b,prior=plant()
    axis=2*np.pi*np.arange(grid)/grid
    basis=np.sqrt(2.)*np.array([np.cos(axis),np.sin(750*axis)])
    drive=(b*rate/(-np.expm1(-rate)))@basis
    symbol=rate[0]*np.arange(1+grid//2,dtype=float)**2
    decay=np.exp(-symbol)
    integral=np.ones_like(decay)
    integral[1:]=-np.expm1(-symbol[1:])/symbol[1:]
    response=integral*np.fft.rfft(drive)
    # For each channel retain all four outcomes, including zero-weight histories.
    signs=np.tile([1.,1.,-1.,-1.],len(probs))
    flips=np.tile([1.,-1.,1.,-1.],len(probs))
    err=np.repeat(probs,4)
    prob=.5*np.where(flips==1,1-err,err)
    fields=np.append(signs,1.)[:,None]*(prior@basis)[None,:]
    model=np.zeros((len(signs),2))
    charges=np.empty((horizon,len(fields)))
    largest=0.
    for t in range(horizon):
        if t==0:
            bit=np.sign(fields[:-1,0])*flips
            model=(bit*(1-2*err))[:,None]*prior
        elif t==1:
            # Subtract the entire observed response to the past command.
            bit=np.sign(fields[:-1,0]-np.sqrt(2.)*act[:-1]*b[0])
            model=bit[:,None]*(prior*np.exp(-rate))+act[:-1,None]*b
        # With known inputs there is no process noise following the second point reading.
        model*=np.exp(-rate)
        act=np.append(-(model@b)/(b@b+.02),0.)
        largest=max(largest,np.max(np.abs(act)))
        model+=act[:-1,None]*b
        hats=np.fft.rfft(fields)*decay+act[:,None]*response
        fields=np.fft.irfft(hats,n=grid)
        charges[t]=.5*np.mean(fields**2,axis=1)+.01*act**2
    cumulative=np.cumsum(charges,axis=0)
    expectation=(cumulative[:,:-1]*prob).reshape(horizon,-1,4).sum(axis=2)
    cert.need(largest<1. and np.isfinite(cumulative).all(),"Invalid physical replay")
    return np.column_stack([expectation,cumulative[:,-1]])


def sensor_fields(grid):
    """Two fixed probes at 0 and pi/2. Enumerate four atoms and four first-period masks."""
    if grid%4 or grid<=42:
        raise ValueError("Probe locations or frequencies unavailable")
    coords=np.array([[8.,-15.],[15.,8.]])/17.
    axis=2*np.pi*np.arange(grid)/grid
    theta=np.arctan2(coords[1],coords[0])
    k=np.array([1.,21.])
    basis=np.sqrt(2.)*np.cos(k[:,None]*axis+theta[:,None])
    matrix=basis[:,[0,grid//4]].T
    readout=np.linalg.inv(matrix)
    rate=-np.log1p(-.001)*k**2
    b=np.array([5.,12.])/13.
    drive=(b*rate/(-np.expm1(-rate)))@basis
    symbol=-np.log1p(-.001)*np.arange(1+grid//2,dtype=float)**2
    decay=np.exp(-symbol)
    integral=np.ones_like(decay)
    integral[1:]=-np.expm1(-symbol[1:])/symbol[1:]
    response=integral*np.fft.rfft(drive)
    atoms=np.array([[1,1],[1,-1],[-1,1],[-1,-1]])@coords/np.sqrt(2.)
    fields=np.tile(atoms@basis,(4,1,1))
    masks=np.array([[0,0],[1,0],[0,1],[1,1]])
    expected=[]
    for t in range(500):
        points=fields[:,:,[0,grid//4]]
        if not t:
            points*=masks[:,None,:]
        estimate=points@readout.T
        if not t:
            mse=np.mean(np.sum((estimate-atoms)**2,axis=-1),axis=1)
            cert.need(np.max(np.abs(mse-[1.,.5,.5,0.]))<2.e-14,"Initial MSE")
        act=-((estimate*np.exp(-rate))@b)/(b@b+.02)
        cert.need(np.max(np.abs(act))<.7,"Probe replay exceeded limit")
        hats=np.fft.rfft(fields)*decay+act[:,:,None]*response
        fields=np.fft.irfft(hats,n=grid)
        expected.append((.5*np.mean(fields**2,axis=-1)+.01*act**2).mean(axis=1))
    return np.cumsum(expected,axis=0)


def sensor_envelope(h=500):
    """Extremal first signals for a separate uniform circular prior with the same covariance."""
    a=np.diag(np.exp(np.log1p(-.001)*np.array([1.,441.])))
    b=np.array([5.,12.])/13.
    p=np.eye(2)-np.outer(b,b)/(b@b+.02)
    g=np.zeros((2,2))
    for _ in range(h):
        late=a@(np.eye(2)+a@g@a)@a
        g=p+p@a@g@a@p
    interest=late-a@g@a
    return np.linalg.eigvalsh(interest/np.trace(late))


def sensor_check():
    references=cert.sensors()
    data=np.column_stack([[y.middle() for y in references[k]] for k in cert.LAYOUTS])
    limits=sensor_envelope()
    gain=1.-data[-1,1:3]/data[-1,0]
    cert.need(limits[0]<gain[0]<0<gain[1]<limits[1] and np.max(np.abs(gain-limits))<.00018,
              "Spectral comparison")
    for grid in (64,128):
        cert.need(np.max(np.abs(sensor_fields(grid)-data))<5.e-12,"Two probe reconstruction")
    info=dict(grids=[64,128],true_sign_pairs=4,prefix_tolerance=5.e-12,mse=[1.,.5,.5,0.],
              final={k:bounds(references[k][-1]) for k in cert.LAYOUTS},
              gains={k:bounds(cert.number(1)-references[k][-1]/references["late"][-1])
                     for k in cert.LAYOUTS[1:]},
              full_over_second=bounds(references["both"][-1]/references["second"][-1]),
              circular_gain_range=[round(x,9) for x in limits])
    return info,data


def bounds(interval,digits=16):
    """Decimal endpoints rounded away from the interior."""
    s=10**digits
    lo=interval.lo*s//cert.UNIT
    hi=cert.up(interval.hi*s,cert.UNIT)
    return [("-" if v<0 else "")+f"{abs(v)//s}.{abs(v)%s:0{digits}d}" for v in (lo,hi)]


def check():
    caps={}
    for h in cert.HORIZONS:
        caps[h]={k:bounds(cert.maximum(h,k)[0]) for k in cert.CLASSES}
    costs,limit=cert.shear()
    early,late,none=(np.array([x.middle() for x in costs[k]]) for k in ("early","late","zero"))
    curves=np.column_stack([late+(1.-2*p)**2*(early-late) for p in NOISE]+[none])
    expected=np.column_stack((np.arange(1,len(early)+1),curves,early/late))
    first=cert.crossing(costs)
    cert.need(first==48 and max(early/late)<float(caps[500]["positive"][0]),"Unexpected example")
    # Use one common tolerance per prefix, in the original units of the cost.
    for grid in GRIDS:
        actual=spatial(grid)
        cert.need(np.max(np.abs(curves-actual))<ABS_TOL and
                  np.array_equal(np.flatnonzero(actual[:,0]>actual[:,-2])+1,np.arange(first,501)),
                  "Field or sensor replay inconsistent with the modal calculation")
    report=dict(bounds=caps,first_loss=first,command_upper=bounds(limit)[1],
                one=bounds(costs["early"][0]/costs["late"][0]),
                final=bounds(costs["early"][-1]/costs["late"][-1]),
                spatial=dict(grids=GRIDS,periods=500,absolute_tolerance=ABS_TOL,
                             true_signs=2,observed_signs=2,crossover_probabilities=NOISE))
    report["probes"],signals=sensor_check()
    return report,np.column_stack([expected,signals])


def draw(out,data,report):
    style()
    fig,(a,b,c)=plt.subplots(1,3,figsize=(12.4,4.55))
    fig.subplots_adjust(left=.068,right=.979,wspace=.41,top=.735,bottom=.235)
    fig.text(.032,.908,"When an earlier observation raises long-run cost",weight="bold",fontsize=15)
    fig.text(.032,.844,"Exact conditional one-step optimization    /    a noisy sign at decision 1    /    exact sign available at decision 2",
             color=GRAY,fontsize=9)
    for ax in (a,b,c):
        ax.grid(axis="y")
    a.set_title("A    Perfect first reading",loc="left",pad=11)
    a.set_xscale("log")
    a.set_xlim(1,500)
    a.set_xticks([1,5,20,100,500],labels=[1,5,20,100,500])
    a.set_ylim(-100,60)
    a.axhline(0,color=INK,lw=.7)
    diff=100*(data[:,7]-1)
    a.plot(data[:,0],diff,lw=2,color=TEAL)
    a.fill_between(data[:,0],diff,where=diff>0,color="#F5DEC7",alpha=.8)
    a.scatter([48],[diff[47]],s=28,facecolor=OCHRE,edgecolor="white",lw=.7,zorder=3)
    a.annotate("Reversal at 48",(48,diff[47]),xytext=(4,30),color=OCHRE,fontsize=8.7,
               arrowprops={"arrowstyle":"-","color":OCHRE})
    a.text(12,-80,"Lower cost",color=TEAL,fontsize=8.7)
    a.set_xlabel("Scoring horizon")
    a.set_ylabel("Excess vs. late information  (%)")
    b.set_title("B    Better state estimates",loc="left",pad=11)
    b.set_xlim(0,100)
    b.set_ylim(-1,55)
    b.set_xlabel("First estimation MSE reduction  (%)")
    b.set_ylabel("Excess cost at 500  (%)")
    b.plot([0,100],[0,diff[-1]],color=OCHRE,lw=1.5)
    rel=100*(1-2*np.array(NOISE))**2
    b.scatter(rel,100*(data[-1,1:1+len(NOISE)]/data[-1,5]-1),s=32,
              color=OCHRE,edgecolor="white",lw=.7,zorder=3,clip_on=False)
    b.text(96,29.8,"+48.25%",ha="right",weight="bold",color=OCHRE,fontsize=8.8)
    b.text(4,19,"No first signal",fontsize=8.5,color=INK)
    c.set_title("C    Sharp uniform bounds",loc="left",pad=11)
    c.set_xscale("log")
    c.set_xlim(1,1000)
    c.set_xticks([1,5,20,100,1000],labels=[1,5,20,100,"1,000"])
    c.set_ylim(1,2.12)
    c.set_yticks([1,1.25,1.5,1.75,2])
    c.set_ylabel("Early / late expected cost")
    c.set_xlabel("Scoring horizon")
    for key,col,name,ls in [("symmetric",OCHRE,"Self-adjoint","-"),
                            ("positive",TEAL,"Positive semidefinite","--")]:
        y=[float(d[key][0]) for d in report["bounds"].values()]
        c.plot(list(report["bounds"]),y,marker="o",markersize=3.6,lw=1.5,color=col,ls=ls,label=name)
    c.legend(loc="upper left",bbox_to_anchor=(.0,.99),fontsize=8.3,frameon=False,borderaxespad=.1)
    fig.text(.032,.047,"A–B use the same two-mode viscous shear. B includes five channels replayed on two grids. C allows a different plant at each horizon.",
             color=GRAY,fontsize=8.6)
    save(fig,out,"earlier")


def sensor_plot(out,data):
    style()
    fig,(a,b)=plt.subplots(1,2,figsize=(10.5,4.45))
    fig.subplots_adjust(left=.077,right=.975,wspace=.26,top=.72,bottom=.235)
    fig.text(.028,.904,"Two equally accurate first observations have opposite effects",weight="bold",fontsize=14.5)
    fig.text(.028,.836,"Same initial distribution, actuator and exact policy    /    both probes read before every action from decision 2",
             color=GRAY,fontsize=9.1)
    a.set_title("A    Cost relative to waiting one period",loc="left",pad=11)
    a.set_xscale("log")
    a.set_xlim(1,500)
    a.set_xticks([1,4,10,50,100,500],labels=[1,4,10,50,100,500])
    a.set_ylim(-39,10)
    a.set_yticks([-30,-20,-10,0,10])
    a.grid(axis="y")
    a.axhline(0,color=INK,lw=.7)
    curves=100*(data[:,9:12]/data[:,8,None]-1)
    for j,(col,ls,name) in enumerate(((OCHRE,"-","A only"),(TEAL,"-","B only"),(INK,"--","Both"))):
        a.plot(data[:,0],curves[:,j],color=col,lw=1.85,ls=ls,label=name)
    a.legend(loc="lower right",ncol=1,frameon=False,fontsize=8.6)
    a.scatter([4],[curves[3,0]],s=29,facecolor=OCHRE,edgecolor="white",lw=.7,zorder=3)
    a.set_ylabel("Excess expected cost  (%)")
    a.set_xlabel("Scoring horizon")
    b.set_title("B    Expected cost over 500 decisions",loc="left",pad=11)
    b.set_xlim(1.98,2.72)
    b.set_ylim(-.55,3.8)
    b.set_yticks([3,2,1,0],labels=["Neither","A only","B only","Both"])
    b.set_xticks([2.,2.2,2.4,2.6])
    b.tick_params(axis="y",length=0,pad=6)
    b.grid(axis="x")
    b.spines["left"].set_visible(False)
    b.axvline(data[-1,8],color=GRAY,ls=":",lw=1.)
    for j,col in enumerate((GRAY,OCHRE,TEAL,INK)):
        x=data[-1,8+j]
        b.plot([data[-1,8],x],[3-j,3-j],lw=1.7,color=col)
        b.scatter([x],[3-j],s=38,color=col,zorder=3)
        b.text(x+.023,3-j,f"{x:.3f}",ha="left",va="center",fontsize=9.2,color=col,weight="bold",
               bbox=dict(facecolor="white",edgecolor="none",pad=.3))
    b.set_xlabel("Expected cost  (lower is better)")
    fig.text(.028,.055,"Either probe halves the first state MSE. Adding A to B removes the remaining error and increases cost by 4.48%.",
             color=GRAY,fontsize=8.7)
    save(fig,out,"probe_choice")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    args=p.parse_args()
    folder=args.results/"wave10_archive/theory"
    folder.mkdir(parents=True,exist_ok=True)
    report,data=check()
    (folder/"earlier.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    with (folder/"earlier.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(("horizon","early","error_10","error_25","error_40","late","untreated","early_over_late",
                    *("probe_"+k for k in cert.LAYOUTS)))
        w.writerows((int(r[0]),*r[1:]) for r in data)
    draw(args.results/"wave10_figures",data,report)
    sensor_plot(args.results/"wave10_figures",data)
    print("Both grids agree at every prefix. First loss",report["first_loss"],"Final ratio",report["final"])


if __name__=="__main__":
    main()
