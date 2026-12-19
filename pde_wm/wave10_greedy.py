"""One-step optimal feedback vs zero in a dissipative self-adjoint system.

Time 1 is the first successor. G acts on y=A x_0, so the *initial*
transition A must not appear twice in a cost. No stability tolerance is
used to classify any sign in the exact shear example.
"""
from __future__ import annotations

from fractions import Fraction as F
import numpy as np


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def matrix(A,B,R,h=None):
    """Cost matrix on the first untreated successor for fixed greedy feedback."""
    A,B,R=(np.asarray(x,dtype=float) for x in (A,B,R))
    n=len(A)
    require(A.shape==(n,n) and B.ndim==2 and B.shape[0]==n and R.shape==(B.shape[1],)*2
            and all(np.isfinite(x).all() for x in (A,B,R)),"Incompatible dynamics")
    require(np.allclose(A,A.T,atol=1.e-14,rtol=0.) and np.max(np.abs(np.linalg.eigvalsh(A)))<1,
            "Require a self-adjoint strict contraction")
    require(np.allclose(R,R.T,atol=1.e-14,rtol=0.) and np.linalg.eigvalsh(R).min()>0,
            "Require strictly positive effort")
    I=np.eye(n)
    Pinv=I+.5*B@np.linalg.solve(R,B.T)
    P=np.linalg.solve(Pinv,I)
    if h is None:
        return np.linalg.solve(Pinv-A@P@A,I)
    require(type(h) is int and h>=1,"Invalid finite horizon")
    s,V=np.linalg.eigh(P)
    root=(V*np.sqrt(s))@V.T
    w,U=np.linalg.eigh(root@A@root)
    factors=np.sum(w[:,None]**(2*np.arange(h)),axis=1)
    v=root@U
    return (v*factors)@v.T


def majorant(t,h):
    """Quadratic majorant of (1+t^2+...+t^(2h-2))^(-1)."""
    require(type(h) is int and h>=1,"Invalid horizon")
    return F(1,h)+F(h-1,h)*(1-t)+F((h-1)*(2*h-1),6*h)*(1-t)**2


def infinite(q=F(999,1000),x=(F(2,5),F(-1))):
    """Exact infinite-horizon costs, B=(1,1), e(u)=u^2/100."""
    a,b=q,q**4
    y,z=a*x[0],b*x[1]
    untreated=(y*y/(1-a*a)+z*z/(1-b*b))/2
    # P = [[51,-50],[-50,51]] / 101. Invert the 2 by 2 matrix P^-1 - A P A.
    l,r,m=51-F(51,101)*a*a,51-F(51,101)*b*b,50+F(50,101)*a*b
    greedy=(r*y*y-2*m*y*z+l*z*z)/(2*(l*r-m*m))
    return untreated,greedy


def integer_trace(stop=1200):
    """Each step is exact in integer units with common cost denominator 100*s^2."""
    require(type(stop) is int and stop>=1,"Invalid prefix")
    D=1000**4
    a,b=999*1000**3,999**4
    M=101*D
    scale=5
    x,y=z,w=2,-5
    j0=jg=sloc=0
    for t in range(1,stop+1):
        scale*=M
        f,g=101*a*x,101*b*y
        u=-50*(a*x+b*y)
        x,y=f+u,g+u
        z,w=101*a*z,101*b*w
        stage=50*(x*x+y*y)+u*u
        jg=jg*M*M+stage
        j0=j0*M*M+50*(z*z+w*w)
        local=50*(f*f+g*g)-stage
        sloc=sloc*M*M+local
        require(101*u+50*(f+g)==0 and abs(u)<scale,"Greedy first-order condition or action bound")
        require(local>0 and 101*local==2500*(f+g)**2,"Non-strict local improvement")
        yield t,scale,j0,jg,sloc,u,local


def exact(stop=1200):
    """Prove the two sign changes by finite comparisons and one infinite-cost bound."""
    zero,greedy=infinite()
    entries=[]
    flips=[]
    sign=None
    for t,s,j0,jg,sloc,u,local in integer_trace(stop):
        v=1 if j0>jg else -1 if j0<jg else 0
        if v!=sign:
            flips.append([t,v])
        sign=v
        den=100*s*s
        entries.append(dict(period=t,gain=100*(j0-jg)/j0,zero=j0/den,
                            greedy=jg/den,local=local/den,sum_local=sloc/den,command=u/s))
    require(jg*greedy.denominator<den*greedy.numerator<j0*greedy.denominator,
            "Finite zero cost does not yet dominate all greedy tails")
    require(flips==[[1,1],[245,-1],[1031,1]],"Different sign runs")
    return dict(q="999/1000",initial=["2/5","-1"],cost="u^2/100",infinite_zero=str(zero),
                infinite_greedy=str(greedy),infinite_gain=float(100*(zero-greedy)/zero),
                changes=flips,exact_count=stop,finite_lower_gap=entries[-1]["zero"]-float(greedy),
                samples=entries)


def three():
    """One fixed shear with a strictly worse greedy prefix for every H >= 2."""
    q=F(1,2)
    a,b,c=decay=(q,q**4,q**9)
    w=tuple(v/256 for v in (b-c,c-a,a-b))
    y=tuple((1-t*t)*v for t,v in zip(decay,w))
    x=tuple(z/t for z,t in zip(y,decay))
    start=x
    require(sum(w)==sum(t*v for t,v in zip(decay,w))==0,"Failure of infinite tie hypotheses")
    require(sum(z*z for z in x)<1,"Saturation possible")
    # Direct check that w solves both inverse systems.
    Aw=[t*v for t,v in zip(decay,w)]
    PAw=[v-F(50,151)*sum(Aw) for v in Aw]
    Pinvw=[v+50*sum(w) for v in w]
    require(tuple(m-t*n for m,n,t in zip(Pinvw,PAw,decay))==y,"Greedy linear system")
    tied=sum(z*v for z,v in zip(y,w))/2
    # The PSD matrix C has norm <= trace(C). A tail upper bound is
    # trace(C)^(2H) times the common infinite cost.
    trace=(1-F(50,151))*sum(decay)
    require(0<trace<a,"Trace comparison")
    n=10
    first=(1-a*a)*w[0]**2/2
    ratio=(trace/a)**(2*n)*tied/first
    require(ratio<1,"Infinite tail not certified")
    z=x
    j,j0=F(0),F(0)
    steps=[]
    for h in range(1,n+1):
        z=[t*v for t,v in zip(decay,z)]
        f=[t*v for t,v in zip(decay,x)]
        u=-F(50,151)*sum(f)
        x=[v+u for v in f]
        c0=sum(v*v for v in z)/2
        stage=sum(v*v for v in x)/2+u*u/100
        j0+=c0
        j+=stage
        require(sum(v*v for v in f)/2>stage and abs(u)<1,"Non-strict or saturated proposal")
        require((h==1 and j0>j) or (h>=2 and j0<j),"Incorrect prefix sign")
        steps.append(dict(period=h,gain=float(100*(j0-j)/j0),saving=str(j0-j)))
    require(j0<j<tied and (tied-j)<=(trace**(2*n))*tied
            and (tied-j0)>=(a**(2*n))*first,"Tail isolation")
    return dict(q=str(q),initial=list(map(str,start)),normal=list(map(str,w)),common_cost=str(tied),
                trace=str(trace),tail_from=n,tail_ratio_upper=float(ratio),steps=steps)


def finite_witness(q,h):
    """Two frequencies, fixed amplitude and a varying initial state for a chosen H."""
    require(isinstance(q,F) and 0<q<1 and type(h) is int and h>=2,"Invalid finite shear")
    a,b=q,q**4
    # In direction (1,-1), the test on the two inverse cost matrices
    # reduces to an upper bound on a sum of scalar majorant errors.
    g=lambda t:(1-t*t)/(1-t**(2*h))
    ga,gb=g(a),g(b)
    err=majorant(a,h)-ga+majorant(b,h)-gb
    C=F((h-1)*(2*h-1),6*h)
    positive=C*F(100,101)*(a-b)**2/2
    return (ga/a,-gb/b),positive-err


def spatial(q,initial,n,steps,stop):
    """Integrate the field with RK4. Only the noise-free grid point at (0,0)
    enters feedback. Energy is integrated directly on the spatial grid."""
    import math
    import torch
    from pde_wm.wave10_galerkin import FourierFlow, embed, project
    nu=-math.log(float(q))
    kmax=n//4
    require(kmax>=len(initial) and 2*kmax*kmax*nu/steps<2.7,"Undersampled heat equation")
    flow=FourierFlow(n,kmax,1/nu,1/steps)
    y=torch.arange(n,dtype=torch.float64)*(2*math.pi/n)
    k=torch.arange(1,len(initial)+1,dtype=y.dtype)
    d=nu*k.square()
    phi=torch.asin((-d).exp())
    modes=math.sqrt(2)*torch.sin(k[:,None]*y+phi[:,None])
    def source(v):
        img=(v@modes)[:,None].expand(n,n)
        return embed(project(img[None],kmax),n)
    w=source(torch.tensor([float(F(z)) for z in initial],dtype=y.dtype)).repeat(2,1,1)
    load=source(-d/torch.expm1(-d))
    cost=torch.zeros(2,dtype=y.dtype)
    action=torch.zeros_like(cost)
    out=[]
    for _ in range(stop):
        action[1]=-flow.physical(w)[1,0,0]/(math.sqrt(2)*(len(initial)+.02))
        drive=action[:,None,None]*load
        for _ in range(steps):
            w=flow.step(w,drive)
        cost+=.5*flow.physical(w).square().mean((-2,-1))+.01*action.square()
        out.append([float(100*(cost[0]-cost[1])/cost[0]),float(action[1])])
    return np.asarray(out)
