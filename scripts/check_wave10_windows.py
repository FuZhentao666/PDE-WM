"""Finite audits of the sharp cost factor for checking every shorter pulse window."""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import windows
from scripts.plot_wave10_step import INK,TEAL,GRAY,OCHRE,BLUE,RED,save,style
import matplotlib.pyplot as plt

check=windows.check


def factors(H,m,q):
    """Independent floating point construction using block lengths and a dense matrix."""
    lengths=np.minimum(m,H-np.arange(0,H,m))
    L=len(lengths)
    d=np.sqrt([np.square(q**np.arange(j)).sum() for j in lengths])
    weights=q**m*d[1:]/d[:-1]
    power=np.maximum(0,np.subtract.outer(np.arange(L),np.arange(L)))
    T=np.eye(L)+2*np.tril(q**(m*power),-1)*(d[:,None]/d[None,:])
    return lengths,d,weights,T


def singular(T):
    u,s,v=np.linalg.svd(T,full_matrices=False)
    return s[0]**2,np.abs(v[0]),np.abs(u[:,0])*s[0]


def multipliers(value,v,w,weights):
    """Recover positive diagonal weights and check every collected coefficient."""
    product=w.copy()
    for i in reversed(range(len(weights))):
        product[i]+=weights[i]*product[i+1]
    h=product/w
    check(np.all(np.diff(h)<=1.e-8) and h[-1]==1.,"Nondecreasing prefix multipliers")
    off=np.r_[weights*product[1:],0.]
    check(np.allclose(product+off,value*v,rtol=1.e-9,atol=2.e-10) and
          np.allclose(off,(h-1)*w,rtol=1.e-9,atol=2.e-10),"Failed dual coefficients")
    return h


def mixture(m,r,q):
    """The penultimate block has m positions. The final block has r."""
    c=np.r_[0.,np.cumsum(q**(2*np.arange(m)))]
    j=np.arange(r)
    survival=(1-c[j]/c[r])/(1-c[j]/c[m])
    prob=-np.diff(np.r_[survival,0.])
    check(prob.min()>-5.e-12 and abs(prob.sum()-1)<5.e-12,"Bad cut probabilities")
    return prob


def reflect(H,m,q,v,d,price=0.,shrink=0.):
    """Simulate common affine forcing period by period, independently of the matrix output."""
    blocks=np.arange(H)//m
    lag=np.arange(H)%m
    ref=(-1.)**blocks*q**lag*v[blocks]/d[blocks]
    load=ref-q*np.r_[0.,ref[:-1]]
    x=0.
    paid=[]
    actions=[]
    compared=0
    smallest=np.inf
    for t in range(H):
        free=q*x+load[t]
        u=0. if lag[t] else -2.*(1-shrink)*free/(1+2*price)
        x=free+u
        fee=2*price*u*u
        paid.append(x*x+fee)
        actions.append(u)
        if lag[t]==0:
            z,y=free,x
            for i in range(t,min(H,t+m)):
                if i!=t:
                    y=q*y+load[i]
                    z=q*z+load[i]
                saving=z*z-y*y-(fee if i==t else 0.)
                check(saving>=-1.e-12*max(1.,z*z),"An inspected charge increased")
                # At q=0 the two continuations coincide after the acted period.
                if i==t or q>0:
                    smallest=min(smallest,saving)
                compared+=1
    check(compared==H,"Unevaluated reflection")
    if shrink:
        check(smallest>0,"Nonzero pulse lacked strict improvement")
    return ref,np.asarray(paid),np.asarray(actions)


def diagnostics(H,m,q2,bracket):
    q=np.sqrt(float(q2))
    lengths,d,k,T=factors(H,m,q)
    value,v,w=singular(T)
    lo,hi,b=bracket
    check(lo/b-1.e-8<=value<=hi/b+1.e-8,"Singular value outside integer bracket")
    if q2==1 and H%m==0:
        check(np.isclose(value,1./np.tan(np.pi/(4*len(lengths)))**2,rtol=1.e-11),
              "Cotangent mismatch")
    if len(lengths)==2:
        check(abs(value-(np.hypot(1.,k[0])+k[0])**2)<1.e-10,"Wrong final correction")
    if len(lengths)>1 and q**m<1.e-6:
        # A numerically repeated singular value need not give a stable vector.
        return None
    multipliers(value,v,w,k)
    if len(lengths)>1:
        r=lengths[-1]
        cut=mixture(m,r,q)
        phase=q**(2*np.arange(m))/d[0]**2
        implied=np.bincount(np.minimum.outer(np.arange(m),np.arange(r)).ravel(),
                            weights=np.outer(phase,cut).ravel(),minlength=r)
        check(np.allclose(implied,q**(2*np.arange(r))/d[-1]**2,atol=1.e-10,rtol=1.e-10),
              "Wrong partial-block weights")
    ref,paid,action=reflect(H,m,q,v,d)
    cost=paid.sum()/np.square(ref).sum()
    check(np.isclose(cost,value,rtol=1.e-11) and
          np.allclose(np.add.reduceat(paid,np.arange(0,H,m)),w*w,atol=1.e-9,rtol=1.e-10),
          "Failure to attain the proposed bound")
    _,other,_=reflect(H,m,q,v,d,price=1.e-9,shrink=1.e-8)
    strict=other.sum()/np.square(ref).sum()
    check(value*(1-3.e-5)<strict<=value+2.e-13,"Strict comparison too far from optimum")
    return cost,strict,np.abs(action).max()


def correction(H,m,q,adv):
    """Signed path bound. Entries contain twice the achieved saving, including effort."""
    lengths,d,weights,T=factors(H,m,q)
    value,v,w=singular(T)
    def cut(t,h):
        return sum(row[min(m,h-s)-1] for s,row in enumerate(adv[:t]))
    extra=cut(H,H)
    if len(lengths)>1 and q>0:
        factors_h=multipliers(value,v,w,weights)
        for i,delta in enumerate(-np.diff(factors_h),1):
            end=i*m
            if i<len(lengths)-1:
                term=cut(end,end)
            else:
                # The averaging variable is the zero-based offset of the last kept command.
                term=sum(p*cut(end-m+1+j,end) for j,p in enumerate(mixture(m,lengths[-1],q)))
            extra=extra+delta*term
    return value,extra


def nonlinear(H,m,q,seeds=48,screen=True):
    """Check all cut inequalities in independent nonlinear, two-coordinate examples."""
    rng=np.random.default_rng(3011+H+m)
    angle=rng.uniform(-np.pi,np.pi,size=H)
    c,s=np.cos(angle),np.sin(angle)
    rot=np.array([[c,-s],[s,c]]).transpose(2,0,1)
    load=rng.normal(size=(H,seeds,2))*.7
    def f(t,x):
        return q*np.tanh(x@rot[t])+load[t]
    norm=lambda x:(x*x).sum(-1)
    x=[rng.normal(size=(seeds,2))]
    z=[x[0]]
    cst=[]
    prefixes=[]
    pulses=counter=0
    levels=np.array([0.,.25,.5,.75,1.])
    for t in range(H):
        z.append(f(t,z[-1]))
        y=f(t,x[-1])
        proposal=-y+rng.normal(size=y.shape)*.45
        u=levels[:,None,None]*proposal
        b=y+u
        raw=norm(b)+.02*norm(u)
        adv=[raw[0]-raw]
        for j in range(t+1,min(H,t+m)):
            b=f(j,b)
            v=norm(b)
            adv.append(v[0]-v)
        v=np.array(adv)
        eligible=(v.cumsum(0)>=0).all(0)
        chosen=np.argmin(np.where(eligible,raw,np.inf),axis=0)
        if not screen:
            chosen=rng.integers(0,len(levels),size=seeds)
        ind=np.arange(seeds)
        prefixes.append(v[:,chosen,ind].cumsum(0))
        x.append(y+u[chosen,ind])
        cst.append(raw[chosen,ind])
        pulses+=(chosen>0).sum()
        counter+=(v[:,chosen,ind]<0).any(0).sum()
    paid=np.array(cst)
    ref=norm(np.array(z[1:]))
    def forward(t,j):
        cur=x[t]
        for i in range(t,j):
            cur=f(i,cur)
        return norm(cur)
    B=np.stack([forward(max(j-m,0),j) for j in range(1,H+1)])
    for t in range(1,H+1):
        lhs=paid[:t].sum(0)
        for j in range(t,min(t+m,H+1)):
            if j>t:
                lhs=lhs+forward(t,j)
            savings=sum(row[min(m,j-i)-1] for i,row in enumerate(prefixes[:t]))
            check(np.allclose(lhs+savings,B[:j].sum(0),atol=2.e-11,rtol=2.e-12),"Cut identity failed")
            if screen:
                check(np.all(lhs<=B[:j].sum(0)+1.e-10),"Prefix cut failed")
    value,extra=correction(H,m,q,prefixes)
    check(np.all(paid.sum(0)+extra<=value*ref.sum(0)+2.e-10),"Signed comparison failed")
    if screen:
        check(np.all(extra>=0),"Negative weighted correction")
    bad=sum((v<0).any(0).sum() for v in prefixes)
    return dict(H=H,m=m,q=q,screen=screen,paths=seeds,commands=int(pulses),
                worse_charge=int(counter),worse_prefix=int(bad),negative_weighted_sum=int((extra<0).sum()))

def draw(dest,cert):
    style()
    a,b=500,1
    base=[r for r in cert if r["H"]==a and r["q_squared"]==str(b)]
    x=np.array([r["m"] for r in base])
    y=np.array([(r["floor"]+r["ceiling"])/2/r["denominator"] for r in base])
    check(np.array_equal(x,np.arange(1,a+1)) and np.all(np.diff(y)<0),"Incomplete window curve")
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12.15,5.1))
    fig.subplots_adjust(left=.09,right=.97,top=.73,bottom=.264,wspace=.30)
    fig.text(.037,.91,"How long must a local comparison be?",fontsize=17,weight="bold")
    fig.text(.038,.847,"Sharp worst case over 500 decisions with nonexpansive free dynamics and arbitrary common forcing. The reference uses zero input.",
             fontsize=10,color=GRAY)
    ax.set_title("A   Longer comparisons reduce the worst ratio",loc="left",pad=10)
    bx.set_title("B   Shortening the final comparison matters",loc="left",pad=10)
    ax.set(xscale="log",yscale="log",xlim=(1,500),ylim=(.73,7.e5),
           xticks=[1,2,5,10,20,50,100,250,500],xticklabels=["1","2","5","10","20","50","100","250","500"],
           yticks=[1,10,100,1000,10000,100000],yticklabels=["1","10","100","1,000","10,000","100,000"],
           ylabel="Cumulative cost ratio",xlabel="Maximum checked length m")
    ax.grid(axis="y")
    ax.minorticks_off()
    ax.plot(x,y,lw=2.4,color=BLUE)
    ax.plot(x[x<=29],np.full(29,a),lw=1.7,color=TEAL,ls="--")
    ax.text(1.32,115,"Full immediate margin also gives a cap of 500",fontsize=8.5,color=TEAL)
    ax.annotate("m = 28    516.31",xy=(28,y[27]),xytext=(38,14500),color=BLUE,weight="bold",
                arrowprops={"arrowstyle":"-","color":BLUE})
    ax.scatter([28,100,250],y[[27,99,249]],s=25,color=BLUE,zorder=5)
    ax.text(9.7,18.3,"m = 100    39.86",fontsize=9,color=BLUE,weight="bold")
    ax.plot([78,100],[30,y[99]],color=BLUE,lw=.8)
    sel=x>=250
    bx.plot(x[sel],y[sel],lw=2.3,color=BLUE)
    bx.set(xlim=(250,500),ylim=(.87,6.2),xticks=[250,300,350,400,450,500],
           xlabel="Maximum checked length m",ylabel="Cumulative cost ratio",yticks=[1,2,3,4,5,6])
    bx.grid(axis="y")
    bx.hlines(y[249],250,499,color=GRAY,ls="--",lw=1.2)
    bx.text(320,5.4,"Rounding up to two full blocks    5.83",fontsize=9,color=GRAY)
    for m,t in ((278,5),(445,2),(499,1.1)):
        check(y[m-1]<=t<y[m-2],"Different cost cutoff")
        bx.scatter([m],[y[m-1]],s=24,color=OCHRE,zorder=5,clip_on=False)
        bx.annotate(f"m = {m}   {y[m-1]:.2f}",xy=(m,y[m-1]),xytext={278:(305,4.64),
             445:(345,1.67),499:(429,3.15)}[m],color=OCHRE,fontsize=9,weight="bold",
             arrowprops={"arrowstyle":"-","color":OCHRE})
    fig.text(.038,.113,"All shorter cumulative comparisons must favor the trial action or tie. Future actions in a comparison are zero. Orange dots mark the first lengths",
             fontsize=9,color=GRAY)
    fig.text(.038,.059,"that guarantee ratios at most 5, 2 and 1.1. Reflections attain the blue curve. The green cap uses a stronger immediate condition.",fontsize=9,color=GRAY)
    save(fig,dest,"window_bound")


def main(root):
    proofs=windows.verify()
    rows=[]
    for r in proofs:
        out=diagnostics(r["H"],r["m"],Fraction(r["q_squared"]),(r["floor"],r["ceiling"],r["denominator"]))
        # The exact endpoints remain authoritative if the maximizing singular vector is ill-conditioned.
        ratio,strict,peak=(None,)*3 if out is None else out
        rows.append(dict(**r,reflection=ratio,strict=strict,largest_command=peak))
    data=[nonlinear(H,m,q,screen=flag) for flag in (True,False) for q in (1.,.95) for H,m in
          ((17,2),(17,3),(18,3),(18,7),(45,19),(16,16))]
    check(all(r["worse_charge"]>0 for r in data),"Need comparisons with distinct signs")
    check(all((r["worse_prefix"]==0)==r["screen"] for r in data),"Unexpected prefix failure count")
    folder=root/"wave10_archive/theory"
    folder.mkdir(parents=True,exist_ok=True)
    doc=dict(intervals=len(rows),trajectories=sum(r["reflection"] is not None for r in rows),
             effort_price=1.e-9,shrink=1.e-8,nonlinear=data)
    with (folder/"window_bound.csv").open("w",encoding="utf-8",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    (folder/"window_bound.json").write_bytes((json.dumps(doc,indent=2,allow_nan=False)+"\n").encode())
    draw(root/"wave10_figures",proofs)
    print(doc["intervals"],"brackets",doc["trajectories"],"reflection paths",
          sum(r["paths"] for r in data),"nonlinear paths")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    main(parser.parse_args().results)
