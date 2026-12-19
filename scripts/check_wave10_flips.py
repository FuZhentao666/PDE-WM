"""Cross-check the sign-held shear using physical Fourier coefficients and second moments."""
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
from paper.wave10.review import flips as exact
from scripts.plot_wave10_step import INK,TEAL,GRAY,OCHRE,BLUE,RED,STROKE,save,style
import matplotlib.pyplot as plt

check=exact.check


def law(h,k):
    n=h-2
    lam=complex(1.-2./h,2.*math.sqrt(n)/h)
    z=complex(1.,-1./math.sqrt(n))/3.
    f=(1-lam)*z
    check(abs(f.real)<1.e-14 and abs(lam)<=1,"Invalid equilibrium")
    return lam,z,complex(0.,f.imag),[(j+1)*h//k-j*h//k for j in range(k)]


def forward(k=16):
    # Integrate each Fourier coefficient over the period under the held profiles.
    lam,z,f,steps=law(500,k)
    omega=np.log(lam)
    factor=np.expm1(omega)/omega
    source,input_mode=f/factor,1./factor
    count=1<<(k-1)
    check(k<=18,"Use small populations only")
    codes=np.arange(count)
    x=np.full(count,z)
    y=x.copy()
    raw=np.zeros(count)
    control=np.zeros(count)
    low,high=1.,0.
    for j,width in enumerate(steps):
        sign=1.-2.*((codes>>(k-1-j))&1)
        for _ in range(width):
            x=lam*x+factor*source*sign
            u=np.clip(-(lam*y).real/1.02,-1.,1.)
            y=lam*y+factor*(source*sign+input_mode*u)
            raw+=.5*np.abs(x)**2
            control+=.5*np.abs(y)**2+.01*u*u
            low=min(low,float(np.abs(u).min()))
            high=max(high,float(np.abs(u).max()))
    return raw,control,low,high


def power(M,Q,n):
    # Iterate v <- M v. The charge after the transition is v' Q v.
    op=np.eye(len(M))
    cost=np.zeros_like(M)
    fee=M.T@Q@M
    while n:
        if n&1:
            cost+=op.T@fee@op
            op=M@op
        fee=fee+M.T@fee@M
        M=M@M
        n//=2
    return op,cost


def expected(h,k,greedy):
    lam,z,f,sizes=law(h,k)
    a=51 if greedy else 1
    M=np.array([[lam.real/a,-lam.imag/a,0.],
                [lam.imag,lam.real,f.imag],[0.,0.,1.]])
    Q=np.diag([.5*a,.5,0.])
    steps={n:power(M,Q,n) for n in sorted(set(sizes))}
    v=np.array([z.real,z.imag,1.])
    P=np.outer(v,v)
    charges=[]
    for width in sizes:
        op,cost=steps[width]
        charges.append(float((cost*P).sum()))
        P=op@P@op.T
        # The next independent symmetric sign erases its cross moment.
        P[2,:2]=P[:2,2]=0.
    return math.fsum(charges)


def fluctuations(h,k):
    """Exact recursions for the covariance of realized costs, using sign innovations."""
    lam,z,f,sizes=law(h,k)
    S=np.array([[lam.real,-lam.imag,0.],[lam.imag,lam.real,f.imag],[0.,0.,1.]])
    v=np.array([z.real,z.imag,1.])
    increments=[]
    stats=[]
    for a in (1,51):
        M=S.copy()
        M[0]/=a
        steps={n:power(M,np.diag([.5*a,.5,0.]),n) for n in sorted(set(sizes))}
        future=np.zeros((2,2))
        response=[]
        for width in reversed(sizes):
            op,charge=steps[width]
            step=charge+op[:2].T@future@op[:2]
            response.append(step[2,:2]+step[:2,2])
            future=step[:2,:2]
        increments.append(response[::-1])
        stats.append(steps)
    P=np.outer(v,v)
    cov=np.zeros((2,2))
    C=np.outer(v,v)
    G=np.outer(v,v)
    for j,width in enumerate(sizes):
        if j>0:
            d,e=increments[0][j],increments[1][j]
            cov[0,0]+=d@P[:2,:2]@d
            cov[1,1]+=e@G[:2,:2]@e
            cov[0,1]+=d@C[:2,:2]@e
        A,B=(t[width][0] for t in stats)
        P=A@P@A.T
        C=A@C@B.T
        G=B@G@B.T
        for x in (P,C,G):
            x[2,:2]=x[:2,2]=0.
    cov[1,0]=cov[0,1]
    return cov


def limits():
    mu,catalan=exact.moments()
    # Independent check with the integral for E(1/V) and E(U).
    x,w=np.polynomial.legendre.leggauss(96)
    inv=np.dot(w,2*(x+1)*32/np.cosh(32*(x+1)))*32
    avg=np.dot(w,1-np.exp(-2.08*(x+1)))/(4*2.08)
    check(abs(4*catalan-inv)<1.e-11 and abs(avg-mu)<1.e-12,"Moment disagreement")
    v=.5*(x+1)
    cov_diag=-np.expm1(-2*2.08*v)/(2*2.08)
    right=-np.expm1(-2*2.08*(1-v))/(2*2.08)
    var_u=2*np.dot(w,cov_diag**2*right)
    rows=[]
    for i in range(1,158):
        t=i/100
        a,b,p=exact.limits(t)
        rows.append(dict(tau=t,aggregate_gain=a,paired_gain=b,win_rate=p))
    check(all(rows[i][k]>rows[i+1][k] for k in ("aggregate_gain","paired_gain","win_rate")
              for i in range(len(rows)-1)),"Monotonicity check failed")
    roots=[]
    for j in range(3):
        a,b=.001,2.5
        for _ in range(50):
            x=(a+b)/2
            if exact.limits(x)[j]>(50 if j==2 else 0):
                a=x
            else:
                b=x
        check(abs(exact.limits(a)[j]-(50 if j==2 else 0))<1.e-9,"Missing threshold")
        roots.append((a+b)/2)
    return dict(mean_U=mu,mean_V=.5,variance_U=var_u,variance_V=1/6,Catalan=catalan,inv_V=4*catalan,roots=roots),rows


def finite():
    k=16
    z,c,lo,hi=forward(k)
    pairs=list(exact.enumerate_pairs(exact.matrix(k,False),exact.matrix(k,True)))
    u,v=np.asarray([(x/exact.UNIT,y/exact.UNIT) for x,y in pairs]).T
    check(0<lo<hi<1 and np.array_equal(z>c,u>v),"Physical sign disagreement")
    check(np.allclose(z,u,atol=1.e-9,rtol=1.e-11) and np.allclose(c,v,atol=1.e-9,rtol=1.e-11),
          "Physical costs outside tolerance")
    brute=np.cov([u,v],bias=True)
    check(np.allclose(fluctuations(500,16),brute,atol=1.e-8,rtol=1.e-11),"Wrong joint second moments")
    report=dict(min_command=lo,max_command=hi,count=len(u),traces=len(u)*500,
                relative_discrepancy=float(np.maximum(abs(z/u-1),abs(c/v-1)).max()))
    # Small floats from integer costs are used only after the exact check.
    order=np.argsort(u)
    check(np.min(np.diff(u[order]))>0,"Ambiguous group limit")
    rows=[]
    for j,index in enumerate(np.split(order,8),1):
        a,b=u[index],v[index]
        rows.append(dict(group=j,n=len(index),first_zero=a[0],last_zero=a[-1],
                         mean_zero=a.mean(),mean_greedy=b.mean(),win_rate=100*(a>b).mean(),
                         paired_contribution=100*(1.-b/a).sum()/len(u),
                         aggregate_contribution=100*(a-b).sum()/u.sum()))
    return report,rows


def scaling():
    tau=1.4
    table=[]
    for j in range(9):
        h=500*4**j
        k=round(math.sqrt(h)/tau)
        z,g=(expected(h,k,b) for b in (False,True))
        cov=fluctuations(h,k)
        nu=18/(h*k)/(4*math.sin(tau)**2)
        eta=18/(h*k)/(4*tau*tau)
        table.append(dict(H=h,segments=k,width=math.sqrt(h)/k,mean_zero=z,mean_greedy=g,
                          aggregate_gain=100*(1.-g/z),mean_V=z*nu,mean_U=g*eta,
                          variance_V=cov[0,0]*nu**2,variance_U=cov[1,1]*eta**2,
                          correlation=cov[0,1]/np.sqrt(cov[0,0]*cov[1,1])))
    check(abs(table[-1]["aggregate_gain"]-exact.limits(tau)[0])<.2,"Slow-moment discrepancy")
    values,_=limits()
    check(all(abs(table[-1][k]-values[k])<.001 for k in ("mean_U","mean_V","variance_U","variance_V"))
          and abs(table[-1]["correlation"])<.001,"Moment discrepancy")
    return table


def draw(dest,groups,curves):
    style()
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.9,4.45))
    fig.subplots_adjust(left=.071,right=.978,top=.81,bottom=.25,wspace=.265)
    fig.text(.035,.924,"Which paths carry the most weight?",fontweight="bold",fontsize=15,color=INK)
    x=np.arange(1,9)
    for panel in (ax,bx):
        panel.axhline(0,color=INK,lw=.9)
        panel.grid(axis="y",color=STROKE)
    for j,(name,col,lab) in enumerate((("paired",RED,"Equal weight per path"),
                                        ("aggregate",TEAL,"Weight by untreated cost"))):
        ax.bar(x+(j-.5)*.38,[r[name+"_contribution"] for r in groups],width=.36,color=col,label=lab)
        bx.plot([r["tau"] for r in curves],[r[name+"_gain"] for r in curves],color=col,lw=2.4)
    ax.set_title("A    Contributions at 500 decisions",loc="left",pad=10)
    bx.set_title("B    Limiting gains with less frequent sign draws",loc="left",pad=10)
    ax.set_xticks(x)
    ax.set_xlabel("Groups ordered by untreated cost (low to high)")
    ax.set_ylabel("Contribution to gain (points)")
    ax.set_ylim(-65,35)
    ax.legend(frameon=False,loc="lower right",fontsize=8.6)
    bx.set_xlabel(r"Time between sign draws in units of $\sqrt{H}$")
    bx.set_ylabel("Gain (%)")
    bx.set_xlim(0,1.58)
    bx.set_ylim(-75,75)
    bx.axvline(1.4,color=GRAY,ls=":",lw=1.1)
    for val,c in zip(exact.limits(1.4)[:2],(TEAL,RED)):
        bx.plot(1.4,val,"o",color=c,ms=5)
        bx.text(1.33,val-6.5,f"{val:+.1f}%",ha="right",va="center",color=c,fontweight="bold")
    fig.text(.035,.076,"A   Each group contains 4,096 equally likely sign histories. The bars sum to −61.74 and +22.97 points, respectively.",fontsize=9,color=GRAY)
    fig.text(.035,.032,"B   The number of decisions grows while the plant changes. Dots mark a sign interval of 1.4 times the square root of the horizon.",fontsize=9,color=GRAY)
    save(fig,dest,"sign_aggregation")


def main(root):
    pop=exact.exact()
    cert,groups=finite()
    limit,curves=limits()
    moments=scaling()
    for k in ("mean_zero","mean_greedy","aggregate_gain"):
        check(abs(pop[k]-moments[0][k])<1.e-8,k)
    folder=root/"wave10_archive/theory"
    folder.mkdir(parents=True,exist_ok=True)
    for name,rows in (("flip_groups",groups),("flip_limit",curves),("flip_scaling",moments)):
        with (folder/(name+".csv")).open("w",encoding="utf-8",newline="") as f:
            out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
    data=dict(population=pop,physical=cert,limit=limit)
    (folder/"flips.json").write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())
    draw(root/"wave10_figures",groups,curves)
    print(cert,limit,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    main(parser.parse_args().results)
