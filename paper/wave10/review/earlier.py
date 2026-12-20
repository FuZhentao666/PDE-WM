"""Outward-rounded arithmetic for the cost of revealing a signal one period earlier."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache

UNIT = 10**85
HORIZONS = (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000)
CLASSES = ("positive", "symmetric", "general")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def up(n, d):
    return -((-n)//d)


@dataclass(frozen=True)
class Enclosure:
    lo: int
    hi: int

    def __post_init__(self):
        need(type(self.lo) is type(self.hi) is int and self.lo <= self.hi, "Invalid interval")

    def __neg__(self):
        return Enclosure(-self.hi,-self.lo)

    def __add__(self, other):
        return Enclosure(self.lo+other.lo,self.hi+other.hi)

    def __sub__(self, other):
        return self+(-other)

    def __mul__(self, other):
        values = (self.lo*other.lo,self.lo*other.hi,self.hi*other.lo,self.hi*other.hi)
        return Enclosure(min(values)//UNIT,up(max(values),UNIT))

    def __truediv__(self, positive):
        need(positive.lo>0, "Nonpositive denominator")
        return self*Enclosure(UNIT**2//positive.hi,up(UNIT**2,positive.lo))

    def power(self, p):
        need(type(p) is int and p>=0, "Invalid power")
        base, result = self, number(1)
        while p:
            if p&1:
                result = result*base
            base = base*base
            p //= 2
        return result

    def inside(self, a, b):
        return a*UNIT < self.lo <= self.hi < b*UNIT

    def middle(self):
        return (self.lo+self.hi)/(2*UNIT)


def number(a, b=1):
    need(b>0, "Invalid rational")
    return Enclosure((a*UNIT)//b,up(a*UNIT,b))


@lru_cache(maxsize=8192)
def envelope(a, b, n, kind):
    """Upper bound on the excess over one for a <= lambda <= b, lower at a=b."""
    need(0<=a<=b<=1 and n>=2 and kind in CLASSES[:2], "Invalid spectral interval")
    if a==1 or b==0:
        return Enclosure(0,0)
    x=number(a.numerator,a.denominator)
    z=number(b.numerator,b.denominator)
    # Both expressions increase with z and with t=1-x^(2n-2) separately.
    one=number(1)
    t=one-x.power(2*n-2)
    sq=z*z
    if kind=="positive":
        return (sq/(one+z))*t*((z*t)/(one-sq+z*t))
    return sq*t*(t/(one-sq+t))


def slope(a,b,n,kind):
    """Derivative numerator with z**(p-1) * t factored out, for z in [a,b]."""
    z=Enclosure(number(a.numerator,a.denominator).lo,number(b.numerator,b.denominator).hi)
    k=2*n-2
    one,two=number(1),number(2)
    t=one-z.power(k)
    dt=-number(k)*z.power(k-1)
    if kind=="positive":
        p=number(3)
        v=one-z*z+z*t
        dv=v+(one+z)*(-two*z+t+z*dt)
        v=(one+z)*v
    else:
        p=two
        v=one-z*z+t
        dv=-two*z+dt
    return (p*t+two*z*dt)*v-z*t*dv


@lru_cache(maxsize=256)
def maximum(n, kind, tol=F(1,10**12)):
    """Certify a global enclosure by bisecting every potentially improving interval."""
    need(type(n) is int and n>=1 and kind in CLASSES and F(1,10**14)<=tol<=F(1,10), "Invalid request")
    if n==1 or kind=="general" or (n==2 and kind=="symmetric"):
        # At two steps maximize lambda^2 (1-lambda^2)/2, giving 1/8.
        q=number((n+1)**2,4*n)
        return q,F(0),0
    stack=[(F(0),F(1))]
    best,top,point,count=0,0,F(0),0
    while stack:
        a,b=stack.pop()
        direction=slope(a,b,n,kind)
        monotone=direction.lo>=0 or direction.hi<=0
        x=(b if direction.lo>=0 else a) if monotone else (a+b)/2
        sample=envelope(x,x,n,kind)
        lo=sample.lo
        if lo>best:
            best,point=lo,x
        hi=sample.hi if monotone else envelope(a,b,n,kind).hi
        need(not monotone or hi-best<=tol*UNIT, "Insufficient numerical precision")
        if hi-best<=tol*UNIT:
            top=max(hi,top)
            count+=1
        else:
            # The peak is usually near the right boundary.
            stack.extend(((a,x),(x,b)))
    need(0<=top-best<=tol*UNIT, "Wrong global bound")
    return Enclosure(UNIT+best,UNIT+top),point,count


def shear(h=500):
    """Direct two-mode simulation in the eigenbasis. All states are charged after acting."""
    need(1<=h<=10000,"Choose a finite horizon")
    q=number(99999,100000)
    r=q.power(750**2)
    sine,cosine=number(480,6409),number(6391,6409)
    a,b=number(1,1280),number(-9,2560)
    slow=cosine*a+sine*b
    fast=cosine*b-sine*a
    initial=(slow/q).power(2)+(fast/r).power(2)
    need(initial.inside(0,1), "Initial norm")
    # First and second probes of the slow mode can both identify the sign
    # when the first action is zero. Start with the positive sign.
    need(slow.lo>0, "First observation does not identify the sign")
    costs={}
    largest=0
    for rule in ("early","late","zero"):
        y,z=slow,fast
        stages=[]
        total=number(0)
        for t in range(1,h+1):
            informed = rule=="early" or (rule=="late" and t>1)
            act = number(-50,51)*(sine*y+cosine*z) if informed else number(0)
            largest=max(largest,-act.lo,act.hi)
            y,z=y+sine*act,z+cosine*act
            total=total+number(1,2)*(y*y+z*z)+number(1,100)*act*act
            stages.append(total)
            y,z=q*y,r*z
        costs[rule]=stages
    need(largest<UNIT, "Command limit reached")
    return costs,Enclosure(0,largest)


def crossing(costs):
    """First prefix at which earlier information costs more. Check the entire suffix."""
    dates=[]
    for t,(e,l) in enumerate(zip(costs["early"],costs["late"],strict=True),1):
        need(e.hi<l.lo or e.lo>l.hi, "Unresolved sign")
        if e.lo>l.hi:
            dates.append(t)
    if not dates:
        return None
    need(dates==list(range(dates[0],len(costs["early"])+1)), "Another reversal")
    return dates[0]


LAYOUTS=("late","first","second","both")


@lru_cache(maxsize=1)
def sensors():
    """Four equiprobable initial states. Work in coordinates scaled by sqrt(2)."""
    q=number(999,1000)
    r=q.power(21**2)
    a,b=number(5,13),number(12,13)
    c,s=number(8,17),number(15,17)
    k=number(50,51)
    one=number(1)
    p00,p11,p01=one-k*a*a,one-k*b*b,-k*a*b
    costs={}
    for label,(mask1,mask2) in zip(LAYOUTS,((0,0),(1,0),(0,1),(1,1)),strict=True):
        averages=[number(0)]*500
        for j,l in ((1,1),(1,-1),(-1,1),(-1,-1)):
            u,v=number(j),number(l)
            x,y=c*u+s*v,-s*u+c*v
            xhat=c*number(j*mask1)+s*number(l*mask2)
            yhat=-s*number(j*mask1)+c*number(l*mask2)
            mse=((x-xhat).power(2)+(y-yhat).power(2))/number(2)
            err=number(2-mask1-mask2,2)
            need(mse.lo<=err.lo<=mse.hi and mse.hi-mse.lo<1000,"Posterior mean squared error")
            for t in range(500):
                x,y=q*x,r*y
                if t==0:
                    act=-k*(a*q*xhat+b*r*yhat)
                    x,y=x+a*act,y+b*act
                else:
                    act=-k*(a*x+b*y)
                    x,y=p00*x+p01*y,p01*x+p11*y
                need(act.inside(-1,1),"Command outside scaled range")
                # Each outcome has mass 1/4 and squared amplitudes were doubled.
                averages[t]=averages[t]+number(1,16)*(x*x+y*y)+number(1,800)*act*act
        total=number(0)
        for t,stage in enumerate(averages):
            total=total+stage
            averages[t]=total
        costs[label]=averages
    for i,(z,p,v,h) in enumerate(zip(*(costs[k] for k in LAYOUTS),strict=True),1):
        delta=z+h-p-v
        need(delta.lo<=0<=delta.hi and delta.hi-delta.lo<10**10,"Observation interaction")
        need(v.hi<z.lo and h.hi<p.lo,"Effect of the second point")
        if i<=3:
            need(p.hi<z.lo and h.hi<v.lo,"Early improvement")
        else:
            need(p.lo>z.hi and h.lo>v.hi,"Reversal from period four")
    return costs


def verify():
    for n in HORIZONS:
        values=[maximum(n,k)[0] for k in CLASSES]
        if n==2:
            need(values[0].hi<values[1].lo and values[1]==values[2]==number(9,8), "Two-step equality")
        if n>2:
            need(values[0].hi<values[1].lo and values[1].hi<values[2].lo,
                 "Class ordering in the tabulated examples")
        if n==500:
            need(values[0].inside(F("1.48847"),F("1.48849")) and
                 values[1].inside(F("1.97427"),F("1.97429")) and
                 values[2].lo==values[2].hi==1255005*UNIT//10000,"Horizon 500 certificate")
        print(n,*(f"{q.lo/UNIT:.11f}" for q in values))
    costs,limit=shear()
    early,late,untreated=[costs[k] for k in ("early","late","zero")]
    need((early[-1]/late[-1]).inside(F("1.4825"),F("1.4827")) and
         (early[0]/late[0]).inside(F(".0657"),F(".0658")) and early[-1].hi<untreated[-1].lo,
         "Shear comparison")
    need(crossing(costs)==48, "First prefix")
    readings=sensors()
    z,p,v,h=[readings[k][-1] for k in LAYOUTS]
    need((p/z).inside(F("1.03834"),F("1.03836")) and
         (v/z).inside(F(".85513"),F(".85515")) and
         (h/v).inside(F("1.04484"),F("1.04486")),"Probe layout check")
    print("Paired H500 expected costs",*[r.middle() for r in (z,p,v,h)])
    print("First extra cost",crossing(costs),"Horizon 500 ratio",(early[-1]/late[-1]).middle(),
          "Largest command below",up(limit.hi*10**7,UNIT)/10**7)


if __name__=="__main__":
    verify()
