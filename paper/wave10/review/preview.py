"""Offline certificate for the steadily forced shear. Only Python integers and fractions."""
from decimal import Decimal,localcontext
from fractions import Fraction as F
import math


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def inward_root(x,places=14):
    """Two rational endpoints enclosing a nonnegative square root."""
    den=10**places
    lo=math.isqrt(x.numerator*den**2//x.denominator)
    return F(lo,den),F(lo+1,den)


def outward(x,digits=24,up=False):
    y=x.numerator*10**digits
    v=-((-y)//x.denominator) if up else y//x.denominator
    return ("-" if v<0 else "")+str(abs(v)//10**digits)+"."+str(abs(v)%10**digits).zfill(digits)


def greedy(H=500):
    """Scale the second coordinate by -sqrt(H-2) so all updates are rational."""
    check(H>=4,"Choose at least four periods")
    n=H-2
    r=F(n,H)
    p=F(1,51)
    alpha=1-p
    a=F(1,3)
    base=a*a*F(n+1,2*n)
    first=prev=None
    x=y=a
    paid=tracking=F(0)
    largest=F(0)
    smallest=F(1)
    rows=[]
    for t in range(1,H+1):
        Y=r*x+F(2,H)*y
        y=r*y-2*r*x+F(2*(H-1),H)*a
        u=-alpha*Y
        x=Y+u
        check(0<-u<1 and x+u/50==0,"Command or first-order equation")
        charge=(x*x+y*y/n)/2+u*u/100
        local=(Y*Y+y*y/n)/2-charge
        check(local==alpha*Y*Y/2 and local>0,"Local saving")
        largest=max(largest,abs(u))
        smallest=min(smallest,abs(u))
        paid+=charge
        tracking+=((x-a)**2+(y-a)**2/n)/2+u*u/100
        terminal=-a*(x-a)+a*(y-a)/2
        check(paid-t*base==tracking-terminal,"Terminal identity")
        ratio=paid/(t*base)
        if ratio>1 and first is None:
            first=t
        if H==500:
            check((ratio<1 if t<20 else ratio>1),"Different greedy crossing")
            # Ordinary errors on the scaled single reading, after perturbing the start.
            check(Y>F(1,1000) and (Y-F(1,1000))**2>F(1,10**6)*(1+(t-1)*alpha),
                  "Probe error could erase a strict saving")
        rows.append(tuple(map(float,(t,paid,base*t,local,u,x,y,ratio,tracking,terminal))))
        prev=ratio
    cert=dict(first_loss=first,first_ratio=rows[0][7],ratio=float(prev),greedy=float(paid),
              untreated=float(base*H),min_abs_command=float(smallest),max_abs_command=float(largest),
              min_local=min(k[3] for k in rows),strict_steps=H,low=outward(prev),high=outward(prev,up=True))
    if H==500:
        robust=[]
        for delta,eps,target in ((F(1,1000),F(1,1000),180),(F(1,10),F(1,100),99)):
            num=inward_root(2*paid)[0]-inward_root(H*delta**2+alpha*H*(H+1)*eps**2/2)[1]
            den=inward_root(2*H*base)[1]+delta*inward_root(F(H))[1]
            floor=(num/den)**2
            cap=largest+alpha*(inward_root(delta**2+(H-1)*alpha*eps**2)[1]+eps)
            check(num>0 and floor>target and cap<1 and a>delta+eps,"Perturbation claim")
            robust.append(dict(radius=str(delta),effective_error=str(eps),ratio_lower=outward(floor,9),
                               command_upper=outward(cap,9,True)))
        cert["robust"]=robust
    return rows,cert


def mul(left,right):
    cols=list(zip(*right))
    return [[sum(a*b for a,b in zip(row,col)) for col in cols] for row in left]


def plans(H,last):
    """Integer Riccati elimination. Matrices represent twice the cost in (x,-sqrt(n)y,1)."""
    check(H>=4 and last>=1,"Invalid horizon")
    n=H-2
    T=3*H
    A=[[3*n,6,0],[-6*n,3*n,2*(H-1)],[0,0,T]]
    X=[[0]*3 for _ in range(3)]
    den=1
    for m in range(1,last+1):
        # R = P + diag(1,1/n,0) = N/D, effort in twice the cost is u^2/50.
        D=den*n
        N=[[n*v for v in row] for row in X]
        N[0][0]+=D
        N[1][1]+=den
        C=D+50*N[0][0]
        check(C>0,"Nonpositive pivot")
        l=mul([N[0]],A)[0]
        gain=tuple(F(-50*v,C*T) for v in l)
        reduced=[[C*N[i][j]-50*N[i][0]*N[0][j] for j in range(3)] for i in range(3)]
        X=mul(list(zip(*A)),mul(reduced,A))
        den=D*C*T*T
        g=math.gcd(den,*(v for row in X for v in row))
        X=[[v//g for v in row] for row in X]
        den//=g
        initial=[[1,1,3]]
        opt=F(mul(mul(initial,X),list(zip(*initial)))[0][0],18*den)
        yield m,gain,opt


def interval(v,D):
    p=v.numerator*D
    return p//v.denominator,-((-p)//v.denominator)


def linear(coeff,x,y,D):
    (a,b),(c,d),(e,f)=coeff
    z,w=x
    u,v=y
    t=(a*z,a*w,b*z,b*w)
    l=(c*u,c*v,d*u,d*v)
    return (min(t)+min(l))//D+e,-((-max(t)-max(l))//D)+f


def square(pair):
    a,b=pair
    return (0 if a<=0<=b else min(a*a,b*b)),max(a*a,b*b)


def closed(H,gain,digits=80,plans_before=None):
    """Outward rounding on an integer lattice, retaining the same first law for H steps."""
    n=H-2
    r=F(n,H)
    a,b,c=gain
    D=10**digits
    command,first,second=[[interval(v,D) for v in row] for row in
        (gain,(r+a,F(2,H)+b,c),(-2*r,r,F(2*(H-1),3*H)))]
    x=y=interval(F(1,3),D)
    low=high=largest=0
    bx=by=x
    for _ in range(H):
        bx=min(bx[0],x[0]),max(bx[1],x[1])
        by=min(by[0],y[0]),max(by[1],y[1])
        u=linear(command,x,y,D)
        x,y=linear(first,x,y,D),linear(second,x,y,D)
        x0,x1=square(x)
        y0,y1=square(y)
        u0,u1=square(u)
        largest=max(largest,-u[0],u[1])
        low+=50*(n*x0+y0)+n*u0
        high+=50*(n*x1+y1)+n*u1
    norm=100*D*D*H*(n+1)
    costs=F(18*low,norm),F(18*high,norm),F(largest,D)
    if plans_before is None:
        return costs
    # Prior plan rows map the next state to all remaining commands.
    # Postmultiply by this law's affine closed-loop map using intervals.
    rows=[command]
    zero=(0,0)
    for u,v,w in plans_before:
        rows.append(tuple(linear((first[j],second[j],w if j==2 else zero),u,v,D) for j in range(3)))
    peak=0
    for plan in rows:
        lower,upper=linear(plan,bx,by,D)
        peak=max(peak,-lower,upper)
    return costs,rows,F(peak,D)


def certify(H=500):
    rows,cert=greedy(H)
    table=[]
    base=F(H*(H-1),18*(H-2))
    prior=[]
    envelope=F(0)
    for m,gain,opt in plans(H,H):
        (lo,hi,peak),prior,worst=closed(H,gain,plans_before=prior)
        envelope=max(envelope,worst)
        check(0<lo<=hi and hi-lo<F(1,10**27),"Inadequate interval precision")
        if m==1:
            check(outward(lo)==cert["low"] and outward(hi,up=True)==cert["high"],"Different greedy value")
        if H==500:
            check((lo>1 if m<=42 else hi<1) and peak<1,"Sign of comparison or action bound")
        table.append((m,lo,hi,peak))
    if H==500:
        check(envelope<1,"Planned command may leave the box")
        _,_,best,_=table[49]
        check(all(lo>best for j,lo,_,_ in table if j!=50),"No separated minimum")
    cert.update(horizon=H,plans=H,planned_upper=outward(envelope,10,True),best=min(table,key=lambda x:x[2])[0],
                first_below=next((m for m,_,hi,_ in table if hi<1),None),
                execute_entire_plan=float(opt/base),max_executed_upper=outward(max(r[3] for r in table),10,True))
    return cert,rows,[(m,outward(lo),outward(hi,up=True),outward(u,10,True)) for m,lo,hi,u in table]


def precise(H,lengths,precision=60):
    """Long-horizon comparison in the rational-coordinate basis, with finite precision."""
    check(H>=4 and min(lengths)>=1 and precision>=32,"Invalid long-horizon check")
    with localcontext() as context:
        context.prec=precision
        D=Decimal
        n=D(H-2)
        r=n/H
        # Set the initial cosine scale to one. The cost ratio is scale invariant.
        A=[[r, -r+1, D(0)],[-2*r,r,2*(n+1)/H],[D(0),D(0),D(1)]]
        At=list(zip(*A))
        Q=[[D(1),D(0),D(0)],[D(0),1/n,D(0)],[D(0),D(0),D(0)]]
        P=[[D(0)]*3 for _ in range(3)]
        def add(X,Y):
            return [[a+b for a,b in zip(u,v)] for u,v in zip(X,Y)]
        def form(M,Q):
            return mul(list(zip(*M)),mul(Q,M))
        results={}
        for m in range(1,max(lengths)+1):
            R=add(P,Q)
            L=mul(R,A)
            g=[-v/(D("0.02")+R[0][0]) for v in L[0]]
            P=add(mul(At,L),[[a*b for b in g] for a in L[0]])
            if m not in lengths:
                continue
            M=[list(row) for row in A]
            M[0]=[a+b for a,b in zip(A[0],g)]
            S=add(form(M,Q),[[a*b/50 for b in g] for a in g])
            v=[[D(1)],[D(1)],[D(1)]]
            remaining=H
            value=D(0)
            while remaining:
                if remaining%2:
                    value+=form(v,S)[0][0]
                    v=mul(M,v)
                remaining//=2
                S=add(S,form(M,S))
                M=mul(M,M)
            results[m]=value/(H*(1+1/n))
        return results


if __name__=="__main__":
    print(certify()[0])
