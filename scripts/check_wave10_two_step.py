"""Check the exact two-period factors and independently integrate both realizing planar systems."""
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
from paper.wave10.review import two_step as cert

Q=math.sqrt(float(cert.B))
C=float(cert.C)
H=cert.H
TINY=1.e-13


def turn(t):
    c=(1-t*t)/(1+t*t)
    s=2*t/(1+t*t)
    return np.array([[c,-s],[s,c]])


def schedule(separate):
    """Prescribe the untreated trajectory and the orientation before either actual rollout."""
    e=np.array([1.,0.])
    if not separate:
        k=.5*float(cert.LO_SUM+cert.HI_SUM)
        yield e*C,e
        for i in range(1,H):
            yield Q**i*np.array([-1/(k-1),(i-1+C)*TINY]),np.array([0.,1.])
        return
    frame=np.eye(2)
    gap=.15*e
    r=.15
    yield C*gap,e
    for i,(a,b) in enumerate(cert.TURNS,1):
        old=frame.T@gap
        z=frame@np.array([old[0]-(.5-1.e-10)*r,b*1.e-9])
        frame=frame@turn(a*1.e-9)
        v=frame[:,0]
        r=v@(z-gap)/C
        gap=gap+v*r
        yield Q**i*z,v
    u,p=frame.T@gap
    first=len(cert.TURNS)+1
    for i in range(first,H):
        z=frame@np.array([u+(C+i-first)*TINY,-p/(float(cert.HIGH)-1)])
        yield Q**i*z,frame[:,0]


def coefficients(separate):
    # Undo each change of input axis. Use a fixed input and prescribed free rotations in this frame.
    last=np.eye(2)
    previous=np.zeros(2)
    out=[]
    for z,v in schedule(separate):
        x,y=v
        basis=np.array([[x,y],[-y,x]])
        mat=Q*basis@last.T
        out.append((mat,basis@(z-Q*previous)))
        last,previous=basis,z
    return out


def replay(separate):
    maps=coefficients(separate)
    label="separate" if separate else "cumulative"
    x,z=np.zeros(2),np.zeros(2)
    twice=raw=0.
    sq=lambda x:float(x@x)
    err=0.
    rows=[]
    for i,(A,f) in enumerate(maps,1):
        z=A@z+f
        y=A@x+f
        action=-y[0]/C
        x=y+np.array([action,0.])
        cost=sq(x)+(C-1)*action**2
        local=C*action**2
        extra=None
        if i<H:
            P,g=maps[i]
            extra=sq(P@y+g)-sq(P@x+g)
        # Sign near a cancellation is verified by the separate rational calculation.
        err=max(err,abs(sq(y)-cost-local),np.abs(A.T@A-float(cert.B)*np.eye(2)).max())
        raw+=sq(z)
        twice+=cost
        rows.append(dict(test=label,period=i,z1=z[0],z2=z[1],x1=x[0],x2=x[1],action=action,
                         local=local/2,additional=None if extra is None else extra/2,
                         cost=cost/2,baseline=sq(z)/2,ratio=twice/raw))
    lo,hi=(cert.LOW,cert.HIGH) if separate else (cert.LO_SUM,cert.HI_SUM)
    cert.need(len(rows)==H and float(lo)<twice/raw<float(hi) and err<1.e-11 and
              max(abs(r["action"]) for r in rows)<=1.+1.e-12,"Failed independent integration")
    return rows,float(err)


def guarded_schedule():
    """Generate the ideal ray, expressed in the fixed Euclidean frame before scaling."""
    v=np.array([1.,0.])
    j=np.array([[0.,-1.],[1.,0.]])
    alpha=1.020001
    r=.054
    yield v*alpha*r,v,r
    gap=v*r
    for k,b in cert.turns():
        y=float(b)*(j@v)
        z=y+gap
        v=turn(float(k))@v
        r=(y@v)/alpha
        yield z,v,r
        gap=gap+r*v
    tangent=j@v
    mu=float(cert.OPT_HIGH/(cert.OPT_HIGH-1))
    y=-mu*(gap@tangent)*tangent
    v=-turn(-.00015)@v
    r=y@v/1.05
    yield y+gap,v,r
    gap=gap+r*v
    r=.0002
    for _ in range(H-49):
        length=np.linalg.norm(gap)
        t=-r/(2*length)
        v=(t*gap+math.sqrt(1-t*t)*(j@gap))/length
        y=-mu*gap+(1.05-mu/2)*r*v
        yield y+gap,v,r
        gap=gap+r*v


def guarded_replay(single):
    """Call the two original selectors with the same five candidates, cost, precision and tolerance."""
    import torch
    from pde_wm.wave10_margin import select
    mats=[]
    last=np.zeros(2)
    for t,(z,v,r) in enumerate(guarded_schedule()):
        basis=np.stack([v,[-v[1],v[0]]])
        F=Q*basis@prev.T if t else Q*np.eye(2)
        target=(Q**t)*(basis@z)
        mats.append((F,target-F@last,-r*Q**t))
        last,prev=target,basis
    records=[]
    x,z=np.zeros(2),np.zeros(2)
    total=base=0.
    for j,(A,f,r) in enumerate(mats):
        y,z=A@x+f,A@z+f
        u=float(np.float32(r)) if single else r
        acts=np.linspace(0.,1.,5)*u
        chosen=y+np.outer(acts,[1.,0.])
        fee=.01*acts**2
        cost=np.sum(chosen**2,axis=-1)/2+fee
        dist=np.sum((chosen-y)**2,axis=-1)/2
        if j+1<H:
            m,g,_=mats[j+1]
            tail=np.sum((chosen@m.T+g)**2,axis=-1)/2
        else:
            tail=np.zeros(5)
        scaled=cost[0]-cost[-1]-dist[-1]-fee[-1]
        records.append((cost,dist,fee,tail,scaled))
        x=chosen[-1]
        total+=cost[-1]
        base+=z@z/2
    values=[torch.tensor(np.array(k),dtype=torch.float64) for k in zip(*records,strict=True)]
    cost,dist,fee,tail,diff=values
    bad=torch.zeros(H,dtype=torch.bool)
    for next_step in (tail,None):
        choice,broken=select(cost,dist,fee,next_step,bad,1.)
        cert.need(len(choice)==H and not broken.any() and (choice==4).all(),
                  "A finite-precision action changed")
    cert.need((tail[:-1,0]>tail[:-1,-1]).all() and float(diff.min())>1.e-9 and max(cost[:,0])<1,
              "Guarded comparisons failed")
    return dict(calls=2*H,full=2*H,minimum_surplus=float(diff.min()),ratio=float(total/base),
                minimum_extra=float((tail[:-1,0]-tail[:-1,-1]).min()))


def plot(p,groups):
    import matplotlib.pyplot as plt
    with plt.rc_context({"font.size":9.5,"axes.spines.right":False,"axes.spines.top":False,
                         "axes.edgecolor":"#79889A","axes.titlepad":11,"text.color":"#172C3F",
                         "axes.labelcolor":"#172C3F","font.family":"DejaVu Sans"}):
        fig,axes=plt.subplots(1,3,figsize=(11.7,3.25),constrained_layout=True,
                              gridspec_kw={"width_ratios":[1,1.1,1.3]})
        a,b,c=axes
        first=groups[0][:23]
        a.plot([r["period"] for r in first],[abs(r["action"]) for r in first],color="#146879",lw=1.8,
               marker="o",ms=3.3)
        b.plot([r["period"] for r in first],[r["cost"] for r in first],color="#146879",lw=2,label="Greedy")
        b.plot([r["period"] for r in first],[r["baseline"] for r in first],color="#984D1D",lw=2,label="Zero")
        b.legend(loc="center right",frameon=False)
        for rows,color,dash in zip(groups,("#146879","#984D1D"),("-","--"),strict=True):
            c.plot([r["period"] for r in rows],[r["ratio"] for r in rows],color=color,ls=dash,lw=1.9,
                   label=("Separate" if rows[0]["test"]=="separate" else "Cumulative")+
                         f"    {rows[-1]['ratio']:.3f}")
        c.legend(loc="upper left",frameon=False,fontsize=9)
        for i,(ax,title,unit) in enumerate(zip(axes,
            ("A    First commands","B    Cost per decision","C    Cumulative cost ratio"),
            ("Absolute action","Stage cost","Cost / untreated cost"),strict=True)):
            ax.set_title(title,loc="left",weight="bold")
            ax.set_xlabel("Decision")
            ax.set_ylabel(unit)
            ax.grid(axis="y",color="#DDE6EA",lw=.6)
            ax.set_axisbelow(True)
            if i<2:
                ax.set_xlim(.5,23.5)
                ax.set_xticks([1,5,10,15,20,23])
            else:
                ax.set_xticks([1,100,200,300,400,500])
            ax.set_ylim(bottom=0)
        fig.savefig(p,dpi=180,bbox_inches="tight",facecolor="white")
        plt.close(fig)


def build(root):
    archive=root/"wave10_archive/theory"
    figs=root/"wave10_figures"
    for d in (archive,figs):
        d.mkdir(parents=True,exist_ok=True)
    doc=cert.run()
    doc["proposal_float64"]=guarded_replay(False)
    doc["proposal_float32"]=guarded_replay(True)
    groups=[]
    for separate in (True,False):
        data,err=replay(separate)
        doc[data[0]["test"]+"_cartesian"]=dict(final_ratio=data[-1]["ratio"],maximum_error=err)
        groups.append(data)
    with (archive/"two_step.csv").open("w",encoding="ascii",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(groups[0][0]),lineterminator="\n")
        writer.writeheader()
        for group in groups:
            writer.writerows(group)
    (archive/"two_step.json").write_bytes((json.dumps(doc,indent=2,allow_nan=False)+"\n").encode())
    plot(figs/"two_step.png",groups)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    build(p.parse_args().results)
