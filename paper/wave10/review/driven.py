"""Exact decision test for the worst driven cost ratio. No third-party packages."""
from fractions import Fraction as F
import math


def require(value,msg):
    if not value:
        raise ValueError(msg)


def parameters(gamma,price):
    gamma,price=F(gamma),F(price)
    require(0<=gamma<=1 and price>=0,"Invalid margin or effort floor")
    a=2/((1+gamma)*(1+2*price))
    p=1-a
    g=p*p+2*price*a*a
    require(g==1-2*gamma*a/(1+gamma) and 0<=g<=1,"Different charge")
    return a,p,g


def classify(H,q2,gamma,price,target):
    """Decide if target strictly exceeds K. No floating-point pivot or branch tests."""
    q2,L=F(q2),F(target)
    require(H>=1 and q2>=0 and L>1,"Expect positive horizon, nonnegative q^2 and target above one")
    a,p,g=parameters(gamma,price)
    # Represent P=x/y. The aligned term is (A*y+B*x)/(C*y-D*x).
    entry=(g*L,L*p*p-g,L-g,a*a)
    scale=math.lcm(*(v.denominator for v in entry))
    A,B,C,D=(int(v*scale) for v in entry)
    t=L/(L-1)
    x,y=0,1
    parallel=0
    for h in range(1,H+1):
        den=C*y-D*x
        if den<=0 or h==H:
            return (den>0)-(den<0),h,parallel+1
        w=x*t.denominator+y*t.numerator
        v=y*t.denominator
        num=A*y+B*x
        if num*v>w*den:
            parallel+=1
            x,y=q2.numerator*num,q2.denominator*den
        else:
            require(parallel==0,"The aligned set must be a suffix in backward order")
            x,y=q2.numerator*w,q2.denominator*v
    raise RuntimeError("Unreachable comparison")


def floating(H,q2,gamma,price,L):
    """Compute the envelope in doubles only to locate a rational test pair."""
    a,p,g=map(float,parameters(gamma,price))
    P=0.
    rows=[]
    for h in range(1,H+1):
        den=L-g-a*a*P
        if den<=0 or h==H:
            return den,rows
        perp=P+L/(L-1)
        aligned=g+p*p*P+(g-a*p*P)**2/den
        choice=aligned>perp
        rows.append((choice,(g-a*p*P)/den if choice else 1/(L-1)))
        P=float(q2)*max(perp,aligned)
    raise RuntimeError("Unreachable numerical comparison")


def locate(H,q2,gamma,price):
    require(H>=2 and q2>0,"The nontrivial case needs H >= 2 and positive q")
    lo,hi=1.,2.
    while floating(H,q2,gamma,price,hi)[0]<=0:
        hi*=2
        require(math.isfinite(hi),"Bracket overflow")
    for _ in range(90):
        mid=(lo+hi)/2
        if mid==lo or mid==hi:
            break
        if floating(H,q2,gamma,price,mid)[0]>0:
            hi=mid
        else:
            lo=mid
    return hi


def certify(H,q2,gamma,price,places=7):
    estimate=locate(H,q2,gamma,price)
    step=10**places
    x=round(step*estimate)
    left,right=F(x-1,step),F(x+1,step)
    below=classify(H,q2,gamma,price,left)
    above=classify(H,q2,gamma,price,right)
    require(below[0]<0<above[0] and below[1]==above[1]==H,"Failed rational bracket")
    return dict(horizon=H,q_squared=str(F(q2)),gamma=str(F(gamma)),price=str(F(price)),
                low=str(left),high=str(right),aligned=below[2],estimate=estimate)


def upper_from_gap(H,price,margin):
    """Rational lower and algebraic upper estimates for the asymptotic factor at q=1."""
    alpha,p,g=parameters(margin,price)
    require(H>=4 and alpha<2,"A positive penalty or margin and at least four steps are needed")
    beta=alpha/(2-alpha)
    check=1/(F(margin)+2*F(price)*(1+F(margin)))
    require(beta==check,"Asymptotic coefficient")
    m=math.isqrt(H)
    low=(H-m)*beta*(1-p**(2*m))
    return float(low),(1+math.sqrt(float(beta*(H-1))))**2


def verify():
    H=500
    rows=[certify(H,q2,gamma,price) for q2 in (F(1),F(H*H-4,H*H))
          for gamma in (0,F(1,2),1) for price in (0,F(1,100))]
    lookup={(r["q_squared"],r["gamma"],r["price"]):r for r in rows}
    for q2 in (F(1),F(H*H-4,H*H)):
        exact=sum(q2**j for j in range(H))
        full=lookup[str(q2),"1","0"]
        require(F(full["low"])<exact<F(full["high"]),"Projection bracket")
        # A first aligned step and only transverse steps after it give this quadratic.
        finite=lookup[str(q2),"1","1/100"]
        a,p,g=parameters(1,F(1,100))
        poly=lambda z:(z-g)*(z-1)-z*a*a*(exact-1)
        require(finite["aligned"]==1 and poly(F(finite["low"]))<0<poly(F(finite["high"])),
                "One-switch lower bracket")
    require(abs(lookup["1","0","0"]["estimate"]-1/math.tan(math.pi/(4*H))**2)<1.e-6,
            "Triangular norm")
    for row in rows:
        if row["q_squared"]=="1" and (row["gamma"]!="0" or row["price"]!="0"):
            low,high=upper_from_gap(H,row["price"],row["gamma"])
            require(low<float(F(row["high"])) and float(F(row["low"]))<high,"Gap bounds")
    return rows


if __name__=="__main__":
    for row in verify():
        print(row)
