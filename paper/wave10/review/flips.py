"""Integer check of three performance summaries for a randomly phased viscous shear."""
from __future__ import annotations

import math

H=500
N=H-2
D=250*51
UNIT=18*N*D**(2*H)
SCALE=10**15


def check(flag,msg):
    if not flag:
        raise ValueError(msg)


def lengths(k):
    check(type(k) is int and 1<=k<=H,"Invalid segment count")
    return tuple((i+1)*H//k-i*H//k for i in range(k))


def matrix(k,greedy):
    """Lower triangle, with cross terms counted twice, over the denominator UNIT."""
    h=51 if greedy else 1
    x,y=[1]+[0]*(k-1),[-1]+[0]*(k-1)
    d=1
    m=[[0]*(i+1) for i in range(k)]
    for j,count in enumerate(lengths(k)):
        for _ in range(count):
            for i in range(j+1):
                a,b=x[i],y[i]
                x[i]=(51//h)*(249*a-b)
                y[i]=51*(498*a+249*b-(499*d if i==j else 0))
            d*=D
            for i in range(j+1):
                v=h*N*x[i]
                for t in range(i+1):
                    m[i][t]=D*D*m[i][t]+(1 if t==i else 2)*(v*x[t]+y[i]*y[t])
    check(18*N*d*d==UNIT,"Wrong duration")
    return m


def enumerate_pairs(left,right):
    """Visit each sign vector once, starting with all positive signs."""
    k=len(left)
    check(len(right)==k and k>0,"Incompatible costs")
    signs=[1]*k
    def visit(i,z,g):
        if i==k:
            yield z,g
            return
        a=sum(left[i][j]*signs[j] for j in range(i))
        b=sum(right[i][j]*signs[j] for j in range(i))
        for s in (1,-1):
            signs[i]=s
            yield from visit(i+1,z+s*a,g+s*b)
    yield from visit(1,sum(r[-1] for r in left),sum(r[-1] for r in right))


def bound_moment(floor):
    """Upper enclosure for exp((1-g/z)/5) by a rational eighth power."""
    return -((-SCALE*(40*SCALE)**8)//(39*SCALE+floor)**8)


def exact(k=16):
    z,g=matrix(k,False),matrix(k,True)
    total=1<<(k-1)
    count=wins=ties=sz=sg=sr=moment=0
    lo=hi=None
    for a,b in enumerate_pairs(z,g):
        check(a>0 and b>0,"Nonpositive cost")
        count+=1
        wins+=int(a>b)
        ties+=int(a==b)
        sz+=a
        sg+=b
        floor=(SCALE*b)//a
        sr+=floor
        moment+=bound_moment(floor)
        lo=floor if lo is None else min(lo,floor)
        hi=floor if hi is None else max(hi,floor)
    check(count==total and sz==count*sum(r[-1] for r in z) and sg==count*sum(r[-1] for r in g),
          "Cross terms failed to cancel")
    denom=count*SCALE
    if k==16:
        check(wins==19334 and not ties,"Wrong sign count")
        check(22965*sz<100000*(sz-sg)<22966*sz,"Wrong difference of expectations")
        check(161738*denom<100000*sr and 100000*(sr+count)<161739*denom,"Wrong paired mean")
        check(1000*moment<963*denom and 10000*963**256<1000**256,"Block probability bound failed")
    return dict(segments=k,paths=count,wins=wins,ties=ties,mean_zero=sz/(UNIT*count),
                mean_greedy=sg/(UNIT*count),aggregate_gain=100*(sz-sg)/sz,win_rate=100*wins/count,
                paired_low=100*(denom-sr-count)/denom,paired_high=100*(denom-sr)/denom,
                minimum_ratio_floor=lo/SCALE,maximum_ratio_floor=hi/SCALE,
                moment_ceiling=moment/denom,upper_probability=min(1.,moment/denom)**256)


def moments(beta=2.08):
    check(beta>0,"Positive damping needed")
    m=(1+math.expm1(-2*beta)/(2*beta))/(2*beta)
    # Euler transform of the alternating reciprocal-square series.
    d=[1/(2*j+1)**2 for j in range(64)]
    g=0.
    for i in range(64):
        g+=d[0]/(2**(i+1))
        d=[x-y for x,y in zip(d,d[1:])]
    return m,g


def laplace(t,beta=2.08):
    check(t>=0 and beta>0,"Invalid transform arguments")
    v=math.sqrt(beta**2+2*t)
    return math.exp((beta-v)/2)*math.sqrt(2/((1+beta/v)+(1-beta/v)*math.exp(-2*v)))


def limits(tau,beta=2.08):
    check(0<tau<math.pi and tau!=math.pi/2 and beta>0,"Stay inside the nonresonant interval")
    m,g=moments(beta)
    r=(tau/math.sin(tau))**2
    probability=4/math.pi*math.fsum((-1)**i*laplace(r*math.pi**2*(2*i+1)**2/4,beta)/(2*i+1)
                                   for i in range(24))
    return 100*(1-2*m*r),100*(1-4*g*m*r),100*probability


if __name__=="__main__":
    print(exact())
    print("Limiting gains and win frequency at 1.4",limits(1.4))
