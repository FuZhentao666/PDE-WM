"""An exact integer polynomial response to a single unknown terminal drive on the Turb grid.

No data from a future date pass through the enclose() interface. The target is
the real RK4 map from a supplied canonical field. See WAVE10_RISK_LAST.md.
"""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement as tuples
import numpy as np

if __package__:
    from . import risk_integer as m, risk_velocity as v, risk_angle as a
else:
    import risk_integer as m, risk_velocity as v, risk_angle as a


Q,Z=m.Q,v.Z
UNIT=Z//Q
GRID=Z//(1<<22)
root,up,mul,need=m.ceilroot,m.ceildiv,v.mul,m.need
SCALE=F(131,100)
LABELS=tuple(t for d in range(7) for t in tuples(range(4),d))
COUNT=(1,5,15,35)
SLICES=(slice(0,1),slice(1,5),slice(5,15),slice(15,35))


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
    need(np.max(np.diff(start+[len(left)]))<=8,"flux summand count")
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
    small=(w+16)>>5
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
    return m.real_field(m.limit(out,2,"scaled divergence")*32)


def rhs(z,f,transform):
    grid=maps(z,transform)
    nonlin=advection(grid[0],grid[1],transform)
    visc=m.scaled(z,-m.R2*m.USE,1000)
    need(f.shape==z.shape and np.array_equal(m.limit(f,8,"drive"),m.real_field(f)),"force")
    return m.real_field(m.limit(nonlin+visc+f,64,"substep slope")),grid


def precise(z):
    """At most 23 amplitude bits per coefficient, with independent exact dyadic scales."""
    alpha=np.abs(z)
    largest=alpha.max(axis=(-3,-2,-1))
    shifts=np.array([[max(0,int(x).bit_length()-23) for x in row] for row in largest],dtype=np.int64)
    s=shifts[:,:,None,None,None]
    y=(alpha+((1<<s)-1))>>s
    total=(y*y).sum(axis=(-3,-2,-1))
    return [[(root(x)<<int(k))*UNIT for x,k in zip(row,scale)] for row,scale in zip(total,shifts)]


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
    floor=n*2000000*UNIT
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
    for _ in range(40):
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
    for k in range(2,7):
        section=[u for u,key in zip(p,LABELS) if len(key)==k]
        rad+=min(sum(abs(x) for x in section),root((1<<k)*sum(x*x for x in section)))
    return p[0]-rad,p[0]+rad


def known_drive(y):
    need(y.shape==(4,) and np.isfinite(y).all() and np.max(np.linalg.norm(y.reshape(2,2),axis=1))<=1.30001,
         "bad observed drive")
    f=np.zeros((2,1,2,64,64),np.int64)
    f[:,0,:,4,0]=[a.near(-2*a.number(x)) for x in y[:2]]
    f[:,0,:,0,4]=[a.near(-a.number(x)) for x in y[2:]]
    return m.real_field(f)


def unknown(n=15):
    need(n in (5,15,35),"order")
    f=np.zeros((2,n,2,64,64),np.int64)
    f[:,1,0,4,0]=a.near(-2*SCALE)
    f[:,2,1,4,0]=a.near(-2*SCALE)
    f[:,3,0,0,4]=a.near(-SCALE)
    f[:,4,1,0,4]=a.near(-SCALE)
    return m.real_field(f)


def incoming(field):
    need(field.shape==(64,33) and field.dtype==np.complex128 and np.isfinite(field).all() and
         np.max(np.abs(field))<=3,"incoming field")
    c=np.concatenate((field[:22,:22],field[-21:,:22]))
    # On the canonical half, binary scaling and nearest-even integer rounding are exact.
    x=np.zeros((1,1,2,64,64),dtype=np.int64)
    d=np.rint(np.stack((c.real,c.imag))*Q).astype(np.int64)
    x[0,0,:,:22,:22]=d[:,:22,:]
    x[0,0,:,-21:,:22]=d[:,22:,:]
    return m.real_field(x).repeat(2,axis=0)


def prefix(field,jets,action,current,paid,transform=m.fft):
    """The known periods include the trial. An unknown drive starts strictly afterwards."""
    need(1<=paid<=7 and action.shape==(8,) and np.max(np.abs(action))<=.300001,"clock or command")
    z=incoming(field)
    f=known_drive(current)
    pulse=f.copy()
    pulse[1,0]+=a.command(action,jets)
    fee=sum(a.number(u)**2 for u in action)/800
    interval=[a.near(fee,Z)]
    r=[31*UNIT]*2
    budget=1
    for k in range(paid):
        z,r=period(z,r,pulse if not k else f,transform)
        interval.append(polynomial(z)[0])
        budget+=pay(z,r)
    return z,r,interval,budget


def terminal(start,degree=2,transform=m.fft,unknown_periods=1):
    z,r,bills,cost=start
    need(degree in (1,2,3) and unknown_periods in (1,2),"response order")
    n=COUNT[degree]
    f=unknown(n)
    y=np.zeros_like(f)
    y[:,0]=z[:,0]
    p=[sum(bills)]+[0]*(len(LABELS)-1)
    for _ in range(unknown_periods):
        y,r=period(y,r,f,transform)
        p=[i+j for i,j in zip(p,polynomial(y))]
        cost+=pay(y,r)
    lo,hi=bound(p,cost)
    return dict(lower=lo,upper=hi,poly=p,error=cost,radii=r,bills=bills,prior_error=start[-1],
                degree=degree,periods=unknown_periods,scale=Z)


def enclose(field,jets,action,current,paid,degree=2,transform=m.fft):
    return terminal(prefix(field,jets,action,current,paid,transform),degree,transform)


def headings(y):
    """Exact integer directions, each scaled by its own positive denominator."""
    from math import lcm
    out=[]
    for u,v in np.asarray(y).reshape(2,2):
        x,z=a.number(u),a.number(v)
        n=lcm(x.denominator,z.denominator)
        need(F(79,100)**2<=x*x+z*z<=F(131,100)**2,"drive radius")
        out.append((int(x*n),int(z*n)))
    return out


def upper_linear(g, direction):
    """Supremum over a larger circular cap, rounded out with the indicated sign."""
    from math import isqrt
    x,y=direction
    r,t=g
    n=x*x+y*y
    b=r*r+t*t
    c=-(x*r+y*t)
    d=abs(x*t-y*r)
    need(n>0,"orientation")
    if c>=0 and 100*c*c>=9*b*n:
        limit=root(b)
    else:
        # If c<0, using .954 in place of sqrt(.91) still increases the signed bound.
        numerator=300*c+954*d
        denominator=10**6*n
        s=isqrt(numerator**2//denominator)
        limit=(-s if numerator<=0 else s+int(s*s*denominator!=numerator**2))
    # Separate radii also cover b rounded independently on the two channels.
    return up(limit*(130001 if limit>=0 else 79999),131000)


def evaluate(p,y):
    """Exact evaluation on the rational current drive, in units of Z."""
    from math import prod
    values=[a.number(q)/SCALE for q in y]
    return sum((c*prod(values[k] for k in label) for c,label in zip(p,LABELS) if c),F())


def narrow(r,current,hold):
    """The support contains a renewal at the final period and, when feasible, a hold."""
    p,error=r["poly"],r["error"]
    lo,hi=bound(p,error)
    need(r["lower"]==lo and r["upper"]==hi and r["periods"]==1,"disk")
    old=headings(current)
    g=(p[1:3],p[3:5])
    rem=hi-p[0]-sum(root(x*x+y*y) for x,y in g)
    y0=p[0]-rem-sum(upper_linear((-x,-y),d) for (x,y),d in zip(g,old))
    y1=p[0]+rem+sum(upper_linear((x,y),d) for (x,y),d in zip(g,old))
    renewal=[max(lo,y0),min(hi,y1)]
    need(renewal[0]<=renewal[1],"empty new drive")
    y0,y1=renewal
    if hold:
        v=evaluate(p,current)
        y0=min(y0,v//1-error)
        y1=max(y1,-((-v)//1)+error)
    return dict(renewal=renewal,eligible=[max(lo,y0),min(hi,y1)])


def choices(r,current):
    """Inner directions for two attempts to witness both signs. No past realizations used."""
    p=r["poly"]
    old=headings(current)
    for sign in (-1,1):
        score=0.
        axis=[]
        for (x,y),(b,c) in zip(old,(p[1:3],p[3:5])):
            def linear(k):
                return F(sign*((b*x+c*y)*(k*k-10000)+(c*x-b*y)*200*k),10000+k*k)
            k=max(range(-70,71),key=linear)
            axis.append(k)
            # Used only to pick a witness, never in a bound.
            score+=float(linear(k)/Z)/float(x*x+y*y)**.5
        yield [*axis,1299 if score>=0 else 801]


def produce(current,trial):
    """Exact rational rotations of the normalized directions, rounded via a dyadic near-unit vector."""
    from math import isqrt
    u,v,b=trial
    need(all(type(k) is int and abs(k)<=70 for k in (u,v)) and b in (801,1299),"rotation")
    result=[]
    for k,(x,y) in zip((u,v),headings(current)):
        n=isqrt((x*x+y*y)<<240)
        fac=F(b<<120,1000*(10000+k*k)*n)
        c,s=k*k-10000,200*k
        need(c*c+s*s==(k*k+10000)**2 and 3*c<=-(k*k+10000),"legal angle")
        result.extend((fac*(c*x-s*y),fac*(c*y+s*x)))
    return result


def verify_point(start,current,trial,transform=m.fft):
    z,r,cost,error=start
    if trial:
        y=produce(current,trial)
        f=np.zeros_like(z)
        f[:,:, :,4,0]=[a.near(-2*x) for x in y[:2]]
        f[:,:, :,0,4]=[a.near(-x) for x in y[2:]]
        f=m.real_field(f)
    else:
        f=known_drive(current)
    z,r=period(z,r,f,transform)
    p=polynomial(z)[0]+sum(cost)
    error+=pay(z,r)
    return dict(trial=trial,lower=p-error,upper=p+error)


def intersection(reports):
    need([x["degree"] for x in reports]==[1,2,3],"incomplete series")
    intervals=[x["eligible"] for x in reports if "eligible" in x]
    if not intervals:
        return None
    lo=max(x for x,y in intervals)
    hi=min(y for x,y in intervals)
    need(lo<=hi,"inconsistent limits")
    return [lo,hi]


def inspect(field,jets,action,current,paid,hold,transform=m.fft):
    """All three degrees are evaluated before consulting any outcomes."""
    import time
    mark=time.perf_counter
    tic=mark()
    try:
        start=prefix(field,jets,action,current,paid,transform)
    except ValueError as exc:
        return dict(failed=str(exc),seconds=mark()-tic,interval=None,series=[],witness=[])
    t0=mark()
    reports=[]
    for i in (1,2,3):
        before=mark()
        try:
            row=terminal(start,i,transform)
        except ValueError as exc:
            row=dict(degree=i,failed=str(exc))
        else:
            row.update(narrow(row,current,hold))
        row["seconds"]=mark()-before
        reports.append(row)
    limits=intersection(reports)
    ready=mark()
    trials=[]
    if limits is not None and limits[0]<=0<=limits[1]:
        successful=[q for q in reports if "poly" in q]
        for trial in list(choices(successful[-1],current))+([[]] if hold else []):
            try:
                test=verify_point(start,current,trial,transform)
            except ValueError as exc:
                test=dict(trial=trial,failed=str(exc))
            trials.append(test)
    return dict(interval=limits,series=reports,witness=trials,known_seconds=t0-tic,
                seconds=ready-tic,witness_seconds=mark()-ready)
