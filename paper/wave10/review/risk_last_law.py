"""Deterministic conditional probability and value bounds for the last Turb renewal."""
from fractions import Fraction as F
from functools import lru_cache
from math import isqrt
if __package__:
    from . import risk_turb_last as z
else:
    import risk_turb_last as z

S=1<<64
N=128
up,need,Z=z.up,z.need,z.Z


def positive(a,b,unit):
    """Pr(A>0) and E[A+] for uniform A between a and b divided by unit. Outward."""
    if b<a:
        a,b=b,a
    if b<=0:
        return 0,0,0,0
    if a>=0:
        return S,S,((a+b)*S)//(2*unit),up((a+b)*S,2*unit)
    return b*S//(b-a),up(b*S,b-a),b*b*S//(2*(b-a)*unit),up(b*b*S,2*(b-a)*unit)


@lru_cache(None)
def angles(n):
    need(n in (4,8,16,32,64,128,256),"angular partition")
    result=[]
    for j in range(n):
        center=z.a.pi()*(F(3,5)+F(4*j+2,5*n))
        c,s=z.a.circle(center)
        result.append((int(c*Z),int(s*Z)))
    return result


def components(g,p,n=N):
    """Lower and upper endpoints for the direction term in each equal-angle cell."""
    a,b=g
    x,y=p
    q=isqrt((x*x+y*y)<<240)
    A,B=(a*x+b*y)<<120,(b*x-a*y)<<120
    norm=z.root(a*a+b*b)
    # Angle halfwidth .4*pi/n < 44/(35*n). Guard all inputs and center rounding by 2^-110.
    pad=up(44*norm,35*n)+up(norm,1<<110)
    limits=[]
    for c,s in angles(n):
        v=A*c+B*s
        limits.append((v//(Z*q)-pad,up(v,Z*q)+pad))
    return limits


def switch(r,current,n=N):
    p=r["poly"]
    lo,hi=z.bound(p,r["error"])
    heads=z.headings(current)
    axes=tuple((p[i],p[i+1]) for i in (1,3))
    R=hi-p[0]-sum(z.root(a*a+b*b) for a,b in axes)
    first,second=[components(q,d,n) for q,d in zip(axes,heads)]
    result=[0]*8
    # For both D and -D, lower p, upper p, lower E[positive part], upper E[positive part].
    for x,y in first:
        for u,v in second:
            for sign,j,g,h in ((1,0,x+u,y+v),(-1,4,-y-v,-x-u)):
                small=131*(sign*p[0]-R)
                large=131*(sign*p[0]+R)
                a,_,c,_=positive(small+80*g,small+130*g,131*Z)
                _,b,_,d=positive(large+80*h,large+130*h,131*Z)
                result[j]+=a
                result[j+1]+=b
                result[j+2]+=c
                result[j+3]+=d
    return [up(k,n*n) if i%2 else k//(n*n) for i,k in enumerate(result)]


def fixed(lo,hi):
    def one(a,b):
        return [int(a>0)*S,int(b>0)*S,max(0,a)*S//Z,up(max(0,b)*S,Z)]
    need(lo<=hi,"order")
    return one(lo,hi)+one(-hi,-lo)


def condition(a,current,age,n=N):
    need(1<=age<=14 and a["interval"] is not None,"scope")
    total=15-max(9,int(age))
    need(500-a["t"]==max(9,int(age))-int(age)+1,"one unknown final period")
    switch_cases=[]
    hold=[]
    for r in a["series"]:
        if "poly" in r:
            switch_cases.append(switch(r,current,n))
            y=z.evaluate(r["poly"],current)
            hold.append((y//1-r["error"],up(y.numerator,y.denominator)+r["error"]))
    hold.extend((w["lower"],w["upper"]) for w in a["witness"] if not w["trial"] and "lower" in w)
    stay=fixed(max(x for x,y in hold),min(y for x,y in hold))
    best=[(min if i%2 else max)(c[i] for c in switch_cases) for i in range(8)]
    pool=[]
    for i,(q,r) in enumerate(zip(best,stay)):
        s=q+(total-1)*r
        pool.append(up(s,total) if i%2 else s//total)
    result={"denominator":total}
    for prefix,x in (("renew",best),("mix",pool)):
        x=x.copy()
        x[1]=min(x[1],S-x[4])
        x[5]=min(x[5],S-x[0])
        x.extend([min(x[2],x[6]),min(x[3],x[7]),x[2]-x[7],x[3]-x[6]])
        for i,key in enumerate(("positive","loss","negative","saving","regret","mean")):
            low,high=x[2*i:2*i+2]
            need(low<=high and (i==5 or low>=0),"conditional interval")
            result[prefix+"_"+key+"_lo"]=low
            result[prefix+"_"+key+"_hi"]=high
    return result
