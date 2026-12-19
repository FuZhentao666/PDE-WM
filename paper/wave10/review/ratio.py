"""Rational lower and upper certificates for the greedy / untreated cost ratio.

Run with Python 3.10 or later. No imports outside the standard library.
The asymptotic argument is in the text. This program checks finite inequalities.
"""
from fractions import Fraction as F


def check(ok,why):
    if not ok:
        raise ArithmeticError(why)


def exp_pos(x,m=48):
    """Enclose exp(x) by bounding the Taylor tail geometrically."""
    check(0<=x<m+2,"Positive Taylor range")
    s=t=F(1)
    for k in range(1,m+1):
        t=t*x/k
        s+=t
    return s,s+(t*x/(m+1))/(1-x/(m+2))


def exp_minus(x,m=14):
    check(0<x<1 and m%2==0,"Need decreasing alternating terms")
    s=t=F(1)
    for k in range(1,m+1):
        t=-t*x/k
        s+=t
    return s-t*x/(m+1),s


def bracket():
    l=F("1.7932821329007610")
    r=F("1.7932821329007611")
    check(1<l<r and exp_pos(l)[1]<1+l+l*l and exp_pos(r)[0]>1+r+r*r,"Stationary point")
    return l,r


def excess():
    l,r=bracket()
    return r/(1+r+r*r),l/(1+l+l*l)


def lower(n,rho=F(1,100)):
    """Conservative analytic ratio at H=n^4 with two heat modes 1 and n^3."""
    check(n>=2 and isinstance(n,int) and rho>0,"Invalid heat family")
    s=F(1,n*n)
    h=n**4
    p=2*rho/(1+2*rho)
    x0,x1=bracket()
    t0,t1=x0*s/2,x1*s/2
    # a=exp(-s^4), d=exp(-s). Bound 1-[(1-t)a+td] from both sides.
    dl=(1-t0)*(s**4-s**8/2)+t0*(s-s*s/2)
    dh=(1-t1)*s**4+t1*s
    check(0<dl<dh<1-p,"Need a separated largest eigenvalue")
    # g(a)>=1/H, g(d)>=1-d^2, so the free inverse form is at least:
    numerator=(1-t1)/h+t0*(2*s-2*s*s)
    # The small eigenvector component is at most the squared mixing/gap ratio.
    power_upper=1/exp_pos(2*h*dl,24)[0]
    denominator=2*dh/(1-power_upper)+p*t1*s*s/(1-dh-p)**2
    return numerator/denominator


def direct_h500(*,full=False):
    """Independent two-rate recursion using rational intervals throughout.

    State coordinates are divided by the signed effective actuator coefficients.
    Greedy propagation uses a two-by-two linear map to avoid dependency blow-up.
    """
    scale=10**40
    def outward(l,h):
        check(l<=h,"Ordered interval")
        return F(l*scale//1,scale),-F((-h)*scale//1,scale)
    def add(a,b):
        return outward(a[0]+b[0],a[1]+b[1])
    def prod(a,b):
        x=[i*j for i in a for j in b]
        return outward(min(x),max(x))
    def const(x):
        q=F(x)
        return q,q
    def mult(x,z):
        return prod(const(x),z)
    def sq(z):
        a,b=z
        return outward(0 if a<=0<=b else min(a*a,b*b),max(a*a,b*b))
    def inv(z):
        check(z[0]>0,"Positive denominator")
        return outward(1/z[1],1/z[0])
    def reciprocal_sum(a):
        u=const(1)
        for _ in range(499):
            u=add(const(1),prod(sq(a),u))
        return inv(u)
    h=2000 if full else 500
    r=F(1,100)
    t=F(1,25)
    q=1-t
    sigma=1+2*r
    a=outward(*exp_minus(F(1,250000)))
    d=outward(*exp_minus(F(106**2,250000)))
    # y_0=sqrt(t*(1-t))*G0^{-1}w in physical coordinates before division by b.
    first=(mult(-q,reciprocal_sum(a)),mult(t,reciprocal_sum(d)))
    def charge(x,y):
        return add(mult(t,sq(x)),mult(q,sq(y)))
    def simulate(active):
        x,y=first
        cost=const(0)
        history=[]
        for _ in range(h):
            if active:
                cmd=mult(-1/sigma,add(mult(t,x),mult(q,y)))
                check(cmd[1]<0 or cmd[0]>0,"Exact local sign undecided")
                u=add(mult(1-t/sigma,x),mult(-q/sigma,y))
                v=add(mult(-t/sigma,x),mult(1-q/sigma,y))
                cost=add(cost,add(charge(u,v),mult(2*r,sq(cmd))))
            else:
                u,v=x,y
                cost=add(cost,charge(u,v))
            history.append(cost)
            x,y=prod(a,u),prod(d,v)
        return history
    controlled=simulate(True)
    reference=simulate(False)
    if full:
        for step,(c,z) in enumerate(zip(controlled,reference),1):
            check(c[0]>z[1] if 208<=step<=1202 else c[1]<z[0],"Finite crossing changed")
    return prod(controlled[499],inv(reference[499]))


def decimal(q,upper=False,digits=14):
    factor=10**digits
    n=-((-q*factor)//1) if upper else q*factor//1
    return ("-" if n<0 else "")+f"{abs(n)//factor}.{abs(n)%factor:0{digits}d}"


def verify():
    low,high=excess()
    check(F(".298425607525639")<low<high<F(".298425607525640"),"Extremal excess")
    a,b=direct_h500(full=True)
    check(F("1.26")<a<b<1+low and b-a<F(1,10**20),"500-period certificate")
    data=[]
    for n in (3,4,8,16,32,64,100,1000,10000,1000000):
        value=lower(n)
        check(1<value<1+low,"Invalid family bound")
        data.append(dict(n=n,periods=n**4,frequency=n**3,excess_pct_above=decimal(100*(value-1))))
    check(value>F("1.29842560752"),"Family has not approached the claimed constant")
    return dict(certified_horizons=[1,2000],excess_interval=[208,1202],all_strict_local=True,
                supremum_excess_pct=[decimal(100*low),decimal(100*high,True)],
                h500_excess_pct=[decimal(100*(a-1)),decimal(100*(b-1),True)],heat=data)


if __name__=="__main__":
    report=verify()
    print("Worst-case excess, percent",*report["supremum_excess_pct"])
    print("500 decisions, percent",*report["h500_excess_pct"])
    print("Strict local savings over",*report["certified_horizons"])
    print("Strict cumulative loss over",*report["excess_interval"])
    for r in report["heat"]:
        print(r["n"],r["excess_pct_above"])
