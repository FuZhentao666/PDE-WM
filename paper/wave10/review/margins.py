"""Exact rational checks for local margins. Uses only Python and its standard library."""
from fractions import Fraction as F


def check(ok, reason):
    if not ok:
        raise ArithmeticError(reason)


def linear(horizon, r):
    """Parameter r=delta/gamma lets both parameters be exact rationals."""
    r = F(r)
    H = horizon
    check(0 <= r <= 1 and H >= 2, "Invalid horizon or margin")
    gamma = r*(H-1)/(H-r*r)
    delta = gamma*r
    b,c = (1-gamma)/(1+gamma), gamma/(1+gamma)
    factor = (H+delta)**2/(H*(1+gamma)**2)
    check(delta*(H-1+delta)==H*gamma**2 and gamma**2<=delta<=gamma,"Bad root")
    # Direct update in the two initially occupied coordinates. The fast mode
    # then dies. The slow mode shifts orthogonally on every remaining period.
    tau = r/H
    step = -(1-tau)/(1+gamma)
    fast, slow = 1+step, tau-step
    check(1+tau**2-fast**2-slow**2 == 2*gamma*step**2,"Wrong local margin")
    check(fast**2+H*slow**2 == factor*(1+H*tau**2),"Sharpness")
    if gamma==0:
        check(factor==H,"Local non-increase")
        return gamma, factor, 0
    count=0
    for h in range(H,0,-1):
        lam = H+delta if h==H else h*(1+gamma)
        check(lam>=1,"Multiplier")
        for k in range(1,h+1):
            weight = factor*k if h==H else (h+delta)*k/(k+delta)
            after = (h-1+delta)*(k-1)/(k-1+delta)
            a = weight-lam*b
            z = lam-1-after
            det = a*z-(lam*c)**2
            target = 0 if h==H else delta*(h-k)*(h*gamma-delta*(h-k))/((k+delta)*(k-1+delta))
            check(a>0 and z>=0 and det>=0 and det==target,"Failed two-coordinate form")
            count += 1
    return gamma, factor, count


def minimum(H, g, L):
    """Minimize the piecewise quadratic in the nonlinear formula."""
    g,L = F(g),F(L)
    check(0<=g<=1 and H>=2 and L>=1,"Invalid nonlinear inputs")
    if g==0:
        return 1/L,F(H)
    total, weight, m = F(0),g,F(1)
    for j in range(1,H):
        m *= L
        total += m
        weight += m*m
        d = total/weight
        if j==H-1 or L*m*d>=1:
            check(m*d<=1 and 0<d<=1/L,"Incorrect active set")
            return d,H/(1+j-total*d)
    raise ArithmeticError("Minimum not found")


def nonlinear(H, gamma, L):
    """Run the full three-coordinate system at zero price in rational coordinates.

    Store the second coordinate divided by sqrt(1-alpha^2), and the third
    coordinate in the same units. These units agree at the transfer step.
    """
    g,L = F(gamma),F(L)
    d, target = minimum(H,g,L)
    a=(1-g)*d/2
    scale=1-a*a
    def free(p):
        x,y,z=p
        distance= -a*(x-1)+scale*y
        return max(0,min(x,1+L*(x-1),1-L*distance)),z,0
    def sq(p):
        x,y,z=p
        return x*x+scale*(y*y+z*z)
    x=z=(1-a*d/L,0,d)
    total,ref=F(0),F(0)
    for i in range(H):
        action=-x[2]
        z,y=free(z),free(x)
        x=(y[0]-a*action,y[1]+action,0)
        check(sq(y)-sq(x)==g*action**2,"Margin is not exact")
        check(x==(1,0,0) and abs(action)<=1,"Control trajectory")
        if i>0:
            check(z==(max(0,1-(L**i)*d),0,0),"Reference trajectory")
        total += sq(x)
        ref += sq(z)
    check(total==H and total/ref==target,"Incorrect nonlinear factor")
    if L==1:
        check(target==H*(H-1+g)/((1+g)*H-1),"Nonexpansive case")
    return target


def positive_price(H,price=F(1,100)):
    """True greedy rule on a fixed globally nonexpansive three-dimensional plant."""
    price=F(price)
    check(price>0 and H>=2,"Positive price")
    w=1+2*price
    d=(H-1)/(H-1+w*w)
    def free(p):
        x,y,z=p
        return max(0,min(x,1+2*price*d-y)),z,0
    x=z=(F(1),F(0),w*d)
    active,ref=F(0),F(0)
    for i in range(H):
        u=-x[2]/w
        y=free(x)
        x=(y[0],y[1]+u,0)
        z=free(z)
        check(abs(u)<1 and x[1]+2*price*u==0,"Not a feasible greedy command")
        active+=sum(v*v for v in x)+2*price*u*u
        ref+=sum(v*v for v in z)
    check(active==H+2*price*w*d*d,"Wrong controlled cost")
    check(ref==1+w*w*d*d+(H-1)*(1-d)**2,"Wrong baseline cost")
    return active/2, ref/2, active/ref


def display(v):
    return dict(fraction=str(v), value=float(v))


def verify():
    forms=0
    limits=[]
    for h in (2,3,4,7,10,32,100):
        for r in (F(0),F(1,100),F(1,3),F(2,3),F(99,100),F(1)):
            g,k,n=linear(h,r)
            forms+=n
            limits.append(dict(horizon=h,gamma=str(g),factor=str(k)))
    checks=[]
    for h in (2,3,4,8,20,50,100,500):
        for g in (F(0),F(1,4),F(1,2),F(1)):
            for L in (F(1),F(11,10),F(2),F(10)):
                val=nonlinear(h,g,L)
                checks.append(dict(horizon=h,gamma=str(g),lipschitz=str(L),factor=str(val)))
    j,j0,ratio=positive_price(500)
    check(245<ratio<F(500**2,999),"Check finite example")
    return dict(forms=forms,linear=limits,nonlinear=checks,
                positive=dict(horizon=500,price="1/100",greedy=display(j),
                              untreated=display(j0),ratio=display(ratio)))


if __name__=="__main__":
    report=verify()
    print("Linear forms",report["forms"])
    print("Nonlinear examples",len(report["nonlinear"]))
    print("At price 0.01", report["positive"])
