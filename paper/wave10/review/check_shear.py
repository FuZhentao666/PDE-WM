"""Self-contained integer and rational checks of the shear examples.

Run with Python 3.10 or later. No packages, files, simulator or GPU needed.
The inequalities use integers or fractions. Floats are used only for display.
This is a separate implementation of the worked examples, not a general
theorem prover. It does not check numerical integration of the PDE.
"""
from fractions import Fraction as F
from itertools import product


def check(ok,reason):
    if not ok:
        raise ArithmeticError(reason)


def gain(free,paid):
    return 100*(1-paid/free)


def dot(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def infinite(A,x):
    """Scalar input with unit coefficients. Solve the policy-evaluation
    equation in the original state coordinates by rational elimination."""
    m=len(A)
    u=[-a/(m+F(1,50)) for a in A]
    L=[[u[j]+(A[i] if i==j else 0) for j in range(m)] for i in range(m)]
    ij=list(product(range(m),repeat=2))
    system=[]
    for i,j in ij:
        row=[int((i,j)==(k,l))-L[k][i]*L[l][j] for k,l in ij]
        row.append(sum(t[i]*t[j] for t in L)/2+u[i]*u[j]/100)
        system.append(row)
    # Solve X-L^T X L = L^T L/2 + u^T u/100 directly.
    for j in range(len(ij)):
        pivot=next(i for i,r in enumerate(system) if i>=j and r[j])
        system[j],system[pivot]=system[pivot],system[j]
        d=system[j][j]
        system[j]=[v/d for v in system[j]]
        for i,row in enumerate(system):
            if i!=j:
                system[i]=[v-row[j]*w for v,w in zip(row,system[j])]
    paid=sum(x[i]*x[j]*row[-1] for (i,j),row in zip(ij,system))
    zero=sum(a*a*v*v/(1-a*a)/2 for a,v in zip(A,x))
    return zero,paid


def autonomous():
    q=F(999,1000)
    free,paid=infinite([q,q**4],[F(2,5),F(-1)])
    x=z=(2,-5)
    j=k=0
    denom=5
    h=1000**4
    scale=101*h
    for t in range(1,1201):
        # The common state denominator is multiplied by scale each step.
        fx=(x[0]*999*1000**3,x[1]*999**4)
        u=-50*sum(fx)
        x=tuple(101*v+u for v in fx)
        z=(z[0]*101*999*1000**3,z[1]*101*999**4)
        denom*=scale
        price=50*dot(x,x)+u*u
        check(abs(u)<denom and price<50*101**2*dot(fx,fx),"Two-mode stage")
        k=k*scale**2+price
        j=j*scale**2+50*dot(z,z)
        check((j<k if 245<=t<=1030 else j>k),"Two-mode prefix")
        if t==500:
            print("Two modes, H500: %+.6f%%" % float(gain(F(j),F(k))))
    check(F(j,100*denom**2)>paid,"Positive gain after 1200")
    print("Two modes, infinite: %+.6f%%" % float(gain(free,paid)))

    A=[F(1,2)**(i*i) for i in range(1,4)]
    w=[F(i,131072) for i in (31,-255,224)]
    z=x=[(1-a*a)*b/a for a,b in zip(A,w)]
    free,paid=infinite(A,x)
    check(free==paid and dot(x,x)<1,"Three-mode infinite tie")
    jf=jg=F(0)
    for t in range(1,11):
        z=[a*b for a,b in zip(A,z)]
        y=[a*b for a,b in zip(A,x)]
        u=-sum(y)/F(302,100)
        x=[v+u for v in y]
        jf+=dot(z,z)/2
        jg+=dot(x,x)/2+u*u/100
        check(jf>jg if t==1 else jf<jg,"Three-mode prefix")
    trace=sum(A)*(1-F(100,302))
    check(trace<A[0] and paid-jg<=trace**20*paid<(1-A[0]**2)*w[0]**2*A[0]**20/2<=free-jf,
          "Distinct geometric tail envelopes")
    print("Three modes: exact infinite tie, strict loss at each finite H >= 2")


q=F(9,10)
cap=F(1,10)
drive=[F(i,1000) for i in (1028,101,-1129)]
radius=F(1,50)*(1+2*q)


def price(x,u):
    return x*x/2+u*u/100


def known():
    check(sum(drive)==0,"Zero temporal mean")
    x=z=j=k=F(0)
    signs=[]
    for t in range(1,501):
        f=drive[(t-1)%3]
        z=q*z+f
        y=q*x+f
        u=min(cap,max(-cap,-50*y/51))
        x=y+u
        check(abs(u)==cap and price(x,u)<y*y/2,"Greedy local descent")
        j+=z*z/2
        k+=price(x,u)
        signs.append(j>k)
        check(k!=j,"Strict prefix comparison")
        if t in (20,500):
            print("Bounded greedy, H%d: %+.6f%%" % (t,float(gain(j,k))))
    check(all(v==(t<69 or t in (70,71,74)) for t,v in enumerate(signs,1)),"Forced sign changes")
    u=(-cap,-cap,cap)
    jf=jg=F(0)
    z0=dot(drive,(q*q,q,1))/(1-q**3)
    x0=(dot(drive,(q*q,q,1))+dot(u,(q*q,q,1)))/(1-q**3)
    x,z=x0,z0
    # Starting at zero adds -q^t x0 to the periodic controlled state.
    # Both endpoints of each resulting free-successor interval clip alike.
    for t,(f,a) in enumerate(zip(drive,u),1):
        y=q*x+f
        for arg in (y,y-q**t*x0):
            check(min(cap,max(-cap,-50*arg/51))==a,"Inductive clipping")
        x=y+a
        z=q*z+f
        check(max(abs(x),abs(z))<=F(11,10),"Orbit bound")
        jg+=price(x,a)
        jf+=z*z/2
    check(x==x0 and z==z0 and jg-jf>3*F(11,10)**2*(2*q**76+q**152),"Persistent loss")
    print("Bounded greedy, limiting average: %+.6f%%" % float(gain(jf,jg)))
    return j


def hidden():
    """Check the optimum over every admissible lag-estimation error.
    The observation at time t-1 and the transition from t-4 to t-3
    give error bounded by radius. The same minimizer at both endpoints
    stays optimal throughout because pairwise cost differences are affine.
    """
    x=z=k=j=F(0)
    for t in range(1,501):
        f=drive[(t-1)%3]
        y=q*x+f
        z=q*z+f
        # Use actual physical states to calculate the feasible interval
        # for proof. This displacement can be tracked by actions alone.
        reset=z-y
        lo=max(-cap,reset-cap/q)
        hi=min(cap,reset+cap/q)
        check(lo<=reset<=hi,"Lost the return option")
        moves=set()
        if t<=3:
            moves.add(F(0))
        else:
            for pred,weight in product((y-radius,y+radius),(F(0),radius)):
                def objective(a):
                    return price(pred+a,a)+weight*abs(a-reset)
                candidates={lo,hi,reset}
                for stationary in ((weight-pred)*50/51,(-weight-pred)*50/51):
                    if lo<=stationary<=hi:
                        candidates.add(stationary)
                moves.add(min(candidates,key=objective))
        check(len(moves)==1,"Actions depend on observation error or penalty")
        u=moves.pop()
        x=y+u
        k+=price(x,u)
        j+=z*z/2
        check(j>=k and (t<=3 or j>k),"Bounded-observation certificate")
    check(gain(j,k)>16,"Expected hidden-drive separation")
    print("Causal reset for all admissible probe errors: %+.6f%%" % float(gain(j,k)))
    return j


def proportional(free,warmup):
    """Prove the whole continuum gains strictly less than 15 percent.
    This enclosure advances x directly. It does not propagate the
    difference from the untreated path. Include a lower bound on effort.
    """
    unit=10**9
    loads=[int(a*unit) for a in drive]
    target=85*unit**2*free
    stack=[(0,0,1)]
    covered=F(0)
    leaves=0
    margin=None
    while stack:
        i,j,n=stack.pop()
        # k in [i,i+1]/n, b in [j,j+1]/(10*n).
        smallest=j*unit//(10*n)
        largest=-((-(j+1)*unit)//(10*n))
        lo=hi=lower=0
        for t in range(500):
            lo=9*lo//10+loads[t%3]
            hi=-((-9*hi)//10)+loads[t%3]
            min_action=0
            if t>=warmup:
                # The next state is nondecreasing in y and equals
                # sign(y) * (|y|-min(k*|y|, b)).
                min_action=min(smallest,i*max(0,lo,-hi)//n)
                if lo>=0:
                    lo-=min(largest,-((-(i+1)*lo)//n))
                else:
                    lo+=min(smallest,i*(-lo)//n)
                if hi>=0:
                    hi-=min(smallest,i*hi//n)
                else:
                    hi+=min(largest,-((i+1)*hi//n))
            check(lo<=hi,"State enclosure")
            lower+=50*max(0,lo,-hi)**2+min_action**2
        if lower>target:
            leaves+=1
            covered+=F(1,n*n)
            margin=lower if margin is None else min(margin,lower)
        else:
            check(n<2**16 and leaves<50000,"Inconclusive proportional bound")
            stack.extend((2*i+a,2*j+b,2*n) for a,b in product((0,1),repeat=2))
    check(covered==1 and margin>target,"Incomplete cover")
    top=gain(free,F(margin,100*unit**2))
    up=-(int((-top*10**8)//1))
    print(f"All proportional rules, warmup {warmup}: upper bound {up//10**8}.{up%10**8:08d}% ({leaves} rectangles)")


if __name__=="__main__":
    autonomous()
    cost=known()
    check(cost==hidden(),"Different untreated cost")
    proportional(cost,0)
    proportional(cost,3)
    print("All exact comparisons passed.")
