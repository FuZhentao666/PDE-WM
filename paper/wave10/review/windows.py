"""Certify finite pulse-window constants by exact tridiagonal elimination.

Usage: python -I -S windows.py
No eigenvalue routine, external package or stored result is used.
"""
from fractions import Fraction
from functools import lru_cache

Q2=(Fraction(1),Fraction(62499,62500),Fraction(81,100))
SELECTED=(1,2,3,5,10,18,20,22,23,25,28,31,32,43,50,64,100,125,167,200,250,333,400,499,500)


def check(ok,message):
    if not ok:
        raise ValueError(message)


@lru_cache(maxsize=256)
def geom(x,n):
    return n if x==1 else (1-x**n)/(1-x)


def subdiag(H,m,q2):
    """Squared subdiagonal of the weighted shift, including the shortened final block."""
    check(type(H) is type(m) is int and 1<=m<=H,"Invalid comparison length")
    check(isinstance(q2,(int,Fraction)) and q2>=0,"Use exact squared factors")
    x=Fraction(q2)
    a,r=divmod(H-1,m)
    if a==0:
        return ()
    k=x**m
    return (k,)*(a-1)+(k*geom(x,r+1)/geom(x,m),)


def above(edges,a,b):
    """Strictly above the largest ratio iff every trailing principal minor is positive.

    Multiply a minor of size d by b**d and the denominators of its d-1 edges.
    """
    check(type(a) is type(b) is int and b>0,"Invalid rational threshold")
    if a<=b:
        return False
    older,old,last=1,a-b,1
    sq=(a+b)**2
    for x in reversed(edges):
        n,d=x.numerator,x.denominator
        now=(a-b)*(n+d)*old-sq*n*last*older
        if now<=0:
            return False
        older,old,last=old,now,d
    return True


def interval(H,m,q2,scale=10**8):
    data=subdiag(H,m,q2)
    if not any(data):
        return scale,scale
    a,b=scale,2*scale
    while not above(data,b,scale):
        a,b=b,2*b
    while b-a>1:
        c=(a+b)//2
        if above(data,c,scale):
            b=c
        else:
            a=c
    check(above(data,b,scale) and not above(data,a,scale),"Indeterminate factor")
    return a,b


def single_length():
    """A comparison at the longest available length alone can violate the bound for all prefixes."""
    z=(-6,-6,-3,3,3,-3)
    u=(10,0,-22,0,0,0)
    x=[]
    diffs=[]
    d=0
    for t,v in enumerate(u):
        saving=[(a+d)**2-(a+d+v)**2 for a in z[t:t+3]]
        check(sum(saving)==0,"The full comparison must tie")
        diffs.append(saving[0])
        d+=v
        x.append(z[t]+d)
    ratio=Fraction(sum(t*t for t in x),sum(t*t for t in z))
    check(min(diffs)<0 and ratio==Fraction(161,27) and above(subdiag(6,3,1),161,27),
          "Missing distinction between one length and all shorter comparisons")
    return ratio


def verify():
    single_length()
    records=[]
    for H in (2,3,5,8,13,500):
        for q2 in Q2:
            for m in (range(1,H+1) if H<500 or q2==1 else SELECTED):
                lo,hi=interval(H,m,q2)
                length=(H-1)//m+1
                r=H-(length-1)*m
                records.append(dict(H=H,m=m,q_squared=str(q2),blocks=length,last=r,
                                    floor=lo,ceiling=hi,denominator=10**8))
    check(interval(3,2,1)==(373205080,373205081),"Wrong short final block")
    check(interval(4,3,1)==(300000000,300000001),"Wrong rational equality endpoint")
    check(interval(500,499,0)==(10**8,10**8),"Wrong common successor")
    return records


if __name__=="__main__":
    results=verify()
    for r in results:
        if r["H"]==500 and r["q_squared"]=="1" and r["m"] in SELECTED:
            print(r["m"],r["blocks"],r["last"],r["floor"]/10**8,r["ceiling"]/10**8)
    print("Certified",len(results),"finite constants")
