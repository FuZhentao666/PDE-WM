"""Two periods under one unknown drive on the given Turb grid, total state degrees four and five.

The price retains twice the state degree. This extension is isolated from the immutable
terminal calculation. See WAVE10_RISK_RENEW.md for scale, support and rounding.
"""
import time
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement as tuples
import numpy as np

if __package__:
    from . import risk_turb_last as last
else:
    import risk_turb_last as last


m,v,a=last.m,last.v,last.a
Q,Z=m.Q,v.Z
UNIT=Z//Q
GRID=Z//(1<<22)
root,up,mul,need=m.ceilroot,m.ceildiv,v.mul,m.need
SCALE=F(131,100)
LABELS=tuple(t for d in range(11) for t in tuples(range(4),d))
COUNT=(1,5,15,35,70,126)
SLICES=(slice(0,1),slice(1,5),slice(5,15),slice(15,35),slice(35,70),slice(70,126))


def check(z):
    m.limit(z,4,"turbulence coefficients")
    need(z.ndim==5 and z.shape[1] in COUNT and z.shape[2:]==(2,64,64) and
         np.array_equal(z,m.real_field(z)),"nonreal field or shape")


@lru_cache(None)
def products(n):
    """All ordered pairs of factors that contribute to retained multiindices."""
    left,right,start=[],[],[]
    for out in LABELS[:n]:
        start.append(len(left))
        for j,x in enumerate(LABELS[:n]):
            for k,y in enumerate(LABELS[:n]):
                if tuple(sorted(x+y))==out:
                    left.append(j)
                    right.append(k)
    need(np.max(np.diff(start+[len(left)]))<=24,"flux summand count")
    return np.asarray(left),np.asarray(right),np.asarray(start)


def maps(z,transform):
    check(z)
    norm=m.norm2(z)
    need(np.max(norm)<=(8*m.COARSE)**2,"norm budget")
    jz=np.stack([-z[:,:,1],z[:,:,0]],axis=2)
    wind=m.scaled(jz,m.Y,m.SAFE)+m.scaled(z,m.X,m.SAFE)
    strain=m.scaled(z,-m.X*m.Y,m.SAFE)+m.scaled(jz,m.X*m.X-m.Y*m.Y,2*m.SAFE)
    value=transform(np.stack((z,wind,strain)))
    w=m.limit(value[0,:,:,0],64,"physical vorticity")
    u=m.limit(value[1],16,"physical velocity")
    s=m.limit(value[2],32,"physical strain")
    return w,u,s,precise(z)


def advection(w,u,transform):
    small=(w+64)>>7
    if w.shape[1]==1:
        flux=m.mul(small[:,:,None],u)
    else:
        left,right,start=products(w.shape[1])
        terms=m.mul(small[:,left,None],u[:,right])
        flux=np.add.reduceat(terms,start,axis=1)
    f=transform(m.limit(flux,64,"scaled physical flux"),True)
    m.limit(f,8,"scaled frequency flux")
    x,y=f[:,:,0],f[:,:,1]
    X,Y=m.mirror(x),m.mirror(y)
    ar,ai=(x+X+1)>>1,(y-Y+1)>>1
    br,bi=(y+Y+1)>>1,(X-x+1)>>1
    out=np.stack([m.PX*ai+m.PY*bi,-m.PX*ar-m.PY*br],axis=2)
    return m.real_field(m.limit(out,2,"scaled divergence")*128)


def rhs(z,f,transform):
    grid=maps(z,transform)
    nonlin=advection(grid[0],grid[1],transform)
    visc=m.scaled(z,-m.R2*m.USE,1000)
    need(f.shape==z.shape and np.array_equal(m.limit(f,8,"drive"),m.real_field(f)),"force")
    return m.real_field(m.limit(nonlin+visc+f,64,"substep slope")),grid


precise=last.precise


def bands(values,extra=True,step=GRID):
    """Squared bounds on individual norms. Return degree envelopes in Z."""
    return [root((1<<i)*sum((root(s)+int(extra))**2 for s in values[q]))*step for i,q in enumerate(SLICES)]


def sizes(grid):
    w,u,s,n=grid
    def upper(x):
        return (np.abs(x)+((1<<32)-1))>>32
    def top(x):
        return (upper(x)**2).sum(2).max(axis=(-2,-1))
    # A coefficient grid of vorticity differences can reach 128 in magnitude.
    sq=upper(w).max(axis=(-2,-1))**2
    vel,sym=top(u),top(s)
    result=[]
    for j in range(len(w)):
        omega=bands(sq[j])
        U=bands(vel[j])
        A=sum(bands(sym[j]))
        L=30*sum(U)+A+up(sum(omega),2)
        residual=0
        if n is not None:
            need(L<=2000*Z,"stage linear budget")
            W=bands([k*k for k in n[j]],False,1)
            d=COUNT.index(w.shape[1])
            residual=sum(mul(p,q) for i,p in enumerate(U) for k,q in enumerate(W) if i+k>d)
        result.append((A,L,residual))
    return result


def radius(r0,params,delta,n):
    # Stage energy bounds avoid a factor proportional to the transport speed in every advance.
    floor=n*5000000*UNIT
    r=r0
    work=diff_sq=0
    free=r0*2400
    old=old_F=old_C=dx=0
    for i,weight in enumerate((1,2,2,1)):
        A,L,tail=params[i]
        C=tail+floor
        big=Z+L
        F0=mul(big+v.BETA*r,r)+C
        W=mul(mul(A,r)+C,r)
        work+=weight*W
        free+=weight*F0
        if i:
            diff=min(F0+old_F,mul(big+v.BETA*(r+old),dx)+mul(delta[i],old)+C+old_C)
            diff_sq+=diff**2
        old,old_F,old_C=r,F0,C
        if i<3:
            den=800 if i<2 else 400
            dx=up((F0 if not i else diff if i==1 else diff+F0),800)
            extra=F0**2 if not i else diff**2 if i==1 else diff*F0
            r=min(r0+up(F0,den),root(r0*r0+up(2*W*Z,den)+up(extra,den**2)))
    bound=root(r0*r0+up(2*work*Z,2400)+up(diff_sq,12*400**2))
    return min(up(free,2400),bound)+31*n*UNIT


def step(z,r,f,transform=m.fft):
    stage=z
    prev=None
    coeff,changes,rates=[],[],[]
    for i in range(4):
        k,grid=rhs(stage,f,transform)
        coeff.append(sizes(grid))
        if i:
            diff=tuple(a-b for a,b in zip(grid[:3],prev[:3]))+(None,)
            changes.append([x[1] for x in sizes(diff)])
        else:
            changes.append([0]*len(z))
        prev=grid
        rates.append(k)
        if i<3:
            den=400 if i==2 else 800
            stage=m.real_field(z+(k+den//2)//den)
    a0,b,c,d=rates
    out=m.real_field(z+(a0+2*b+2*c+d+1200)//2400)
    return out,[radius(t,[x[j] for x in coeff],[x[j] for x in changes],z.shape[1]) for j,t in enumerate(r)]


def period(z,r,f,transform):
    for t in range(40):
        z,r=step(z,r,f,transform)
        need(max(r)<Z,"residual limit")
    return z,r


def polynomial(z):
    """Difference of exact endpoint energies in Z, including all powers of the coordinates."""
    check(z)
    need(len(z)==2,"need two branches")
    coeff=defaultdict(int)
    n=z.shape[1]
    for sign,block in zip((-1,1),z):
        columns=[list(map(int,x[:,m.USE].ravel())) for x in block]
        for i,row in enumerate(columns):
            for j in range(i,n):
                label=tuple(sorted(LABELS[i]+LABELS[j]))
                coeff[label]+=sign*(1 if i==j else 2)*sum(a*b for a,b in zip(row,columns[j]))
    return [coeff[k]*(Z//(2*Q**2)) for k in LABELS]


def pay(z,r):
    g=m.norm2(m.limit(z,4,"energy frequency"),deriv=True)
    return sum(mul(sum(bands(row,False,Z//m.COARSE)),e)+441*mul(e,e) for row,e in zip(g,r))


def bound(p,error):
    """Two separate closed unit disks. Monomial l2 norm in degree k is at most 2^(k/2)."""
    need(len(p)==len(LABELS) and type(error) is int and error>=0 and
         all(type(x) is int for x in p),"energy polynomial")
    rad=error+root(p[1]**2+p[2]**2)+root(p[3]**2+p[4]**2)
    for k in range(2,11):
        section=[u for u,key in zip(p,LABELS) if len(key)==k]
        rad+=min(sum(abs(x) for x in section),root((1<<k)*sum(x*x for x in section)))
    return p[0]-rad,p[0]+rad


def unknown(n):
    need(n in (5,15,35,70,126),"order")
    f=np.zeros((2,n,2,64,64),np.int64)
    f[:,1,0,4,0]=a.near(-2*SCALE)
    f[:,2,1,4,0]=a.near(-2*SCALE)
    f[:,3,0,0,4]=a.near(-SCALE)
    f[:,4,1,0,4]=a.near(-SCALE)
    return m.real_field(f)


def terminal(start,degree,transform=m.fft,unknown_periods=2):
    z,r,bills,cost=start
    need(degree in (4,5) and unknown_periods==2,"response order")
    n=COUNT[degree]
    f=unknown(n)
    y=np.zeros_like(f)
    y[:,0]=z[:,0]
    p=[sum(bills)]+[0]*(len(LABELS)-1)
    for j in range(unknown_periods):
        y,r=period(y,r,f,transform)
        p=[i+j for i,j in zip(p,polynomial(y))]
        cost+=pay(y,r)
    lo,hi=bound(p,cost)
    return dict(lower=lo,upper=hi,poly=p,error=cost,radii=r,bills=bills,prior_error=start[-1],
                degree=degree,periods=unknown_periods,scale=Z)


def partition(transform):
    """Only split along independent channels. Every grid transform is unmodified."""
    def apply(x,inverse=False):
        q=x.reshape(-1,2,64,64)
        if len(q)<=252:
            return transform(x,inverse)
        return np.concatenate([transform(q[i:i+252],inverse) for i in range(0,len(q),252)],axis=0).reshape(x.shape)
    return apply


def restrict(row,current):
    p=row["poly"]
    lo,hi=bound(p,row["error"])
    need((lo,hi)==(row["lower"],row["upper"]) and row["periods"]==2,"disk bound")
    old=last.headings(current)
    g=(p[1:3],p[3:5])
    width=hi-p[0]-sum(root(x*x+y*y) for x,y in g)
    a0=p[0]-width-sum(last.upper_linear((-x,-y),k) for (x,y),k in zip(g,old))
    b0=p[0]+width+sum(last.upper_linear((x,y),k) for (x,y),k in zip(g,old))
    need(max(lo,a0)<=min(hi,b0),"empty two-period support")
    return [max(lo,a0),min(hi,b0)]


def intersect(rows):
    intervals=[r["eligible"] for r in rows if "eligible" in r]
    if not intervals:
        return None
    lo=max(x for x,y in intervals)
    hi=min(y for x,y in intervals)
    need(lo<=hi,"empty degree intersection")
    return [lo,hi]


def sign(interval):
    return 0 if interval is None else int(interval[0]>0)-int(interval[1]<0)


def merge(early,late,dates,L):
    need(len(dates)>=1 and dates==list(range(L-2,dates[-1]+1)) and dates[-1]<=L and 3<=L<=8,"clock")
    need((len(late)==1)==(L-1 in dates) and len(late)<=1,"late response")
    if early is None:
        return None
    if not late:
        return early
    l=intersect(late)
    if l is None:
        return None
    return [min(early[0],l[0]),max(early[1],l[1])]


def prove(field,jets,action,current,dates,L,transform=m.fft):
    fft=partition(transform)
    mark=time.perf_counter
    tic=mark()
    need(3<=L<=8 and min(dates)==L-2,"two unknown periods")
    early=[]
    start=None
    for i in (4,5):
        stamp=mark()
        try:
            if start is None:
                start=last.prefix(field,jets,action,current,L-2,fft)
            row=terminal(start,i,fft)
        except ValueError as exc:
            row=dict(degree=i,failed=str(exc))
        else:
            row["eligible"]=restrict(row,current)
        early.append(dict(row,seconds=mark()-stamp))
        if sign(intersect(early)):
            break
    late=[]
    if L-1 in dates:
        stamp=mark()
        try:
            row=last.terminal(last.prefix(field,jets,action,current,L-1,fft),3,fft)
        except ValueError as exc:
            row=dict(degree=3,failed=str(exc))
        else:
            row.update(last.narrow(row,current,L in dates))
        late.append(dict(row,seconds=mark()-stamp))
    return dict(early=early,late=late,dates=dates,L=L,seconds=mark()-tic,
                interval=merge(intersect(early),late,dates,L))
