"""Rational residual proof for a pair of periodic vorticity fields. Standard library only."""
from fractions import Fraction as F
from functools import lru_cache

END = F(1,10)
NU = F(1,100)
DEGREE = 4
# Wave vectors are (x,y). The real coefficients below multiply complex exponentials.
BACK = {(a,2*b): F(a*b,4) for a in (-1,1) for b in (-1,1)}
GAP = {p:F(1,2) for p in ((1,0),(-1,0),(0,2),(0,-2))}
LOAD = {(4,0):-1,(-4,0):-1,(0,4):-2,(0,-4):-2}


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def total(*terms):
    coeff={}
    for scale,poly in terms:
        for k,v in poly.items():
            coeff[k]=coeff.get(k,0)+scale*v
    return {k:v for k,v in coeff.items() if v}


def dot(a,b):
    return sum(c*b.get((-i,-j),0) for (i,j),c in a.items())


def laplace(u):
    return {k:-(k[0]**2+k[1]**2)*v for k,v in u.items()}


def advect(u,v):
    """Coefficient of -velocity(u) dot gradient(v)."""
    z={}
    for (i,j),a in u.items():
        c=F(a,i*i+j*j)
        for (k,l),b in v.items():
            det=j*k-i*l
            if det:
                m=i+k,j+l
                z[m]=z.get(m,0)+det*c*b
    return total((1,z))


def rhs(p,j):
    """Time power j of the right hand side, retaining load and viscosity powers."""
    groups={}
    for (i,a,b),u in p.items():
        if i==j:
            groups.setdefault((a,b+1),[]).append((1,laplace(u)))
        for (r,c,d),v in p.items():
            if i+r==j:
                groups.setdefault((a+c,b+d),[]).append((1,advect(u,v)))
    if j==0:
        groups.setdefault((1,0),[]).append((1,LOAD))
    out={}
    for key,terms in groups.items():
        row=total(*terms)
        if row:
            out[(j,*key)]=row
    return out


def translate(w):
    """Translation by (pi, pi/2) on the even-y sublattice."""
    need(all(j%2==0 for i,j in w),"Unexpected y frequency")
    return {(i,j):(-v if (i+j//2)%2 else v) for (i,j),v in w.items()}


def polynomial(sign):
    p={(0,0,0):total((1,BACK),(F(sign,2),GAP))}
    for j in range(DEGREE):
        for (_,a,b),u in rhs(p,j).items():
            p[j+1,a,b]=total((F(1,j+1),u))
    return p


def residual(p):
    """Exact substitution of the polynomial including all time powers through eight."""
    result={}
    for j in range(2*DEGREE+1):
        current=rhs(p,j)
        for (r,a,b),u in p.items():
            if r==j+1:
                idx=j,a,b
                current[idx]=total((1,current.get(idx,{})),(-r,u))
        result.update({k:u for k,u in current.items() if u})
    need(result and min(k[0] for k in result)==DEGREE,"Uncancelled low-order coefficient")
    return result


def wave_limit(p):
    return max(max(abs(i),abs(j)) for u in p.values() for i,j in u)


@lru_cache(maxsize=1)
def coefficients():
    p=polynomial(1)
    q=polynomial(-1)
    need(q=={k:translate(w) for k,w in p.items()} and translate(LOAD)==LOAD,"Broken translation")
    rem=residual(p)
    need((wave_limit(p),wave_limit(rem))==(10,20),"Unexpected band")
    for u in [*p.values(),*rem.values()]:
        need((0,0) not in u and all(u.get((-i,-j))==v for (i,j),v in u.items()),
             "Non-real or nonzero mean")
    init=total((1,p[0,0,0]),(-1,q[0,0,0]))
    need(init==GAP and dot(GAP,GAP)==1,"Initial distance")
    for w in (p[0,0,0],q[0,0,0]):
        need(dot(w,w)==F(1,2) and dot(w,advect(w,w))==0,"Initial energy")
    projected={k:dot(GAP,total((1,w),(-1,q[k]))) for k,w in p.items()}
    first={(a,b):v for (j,a,b),v in projected.items() if j==1 and v}
    need(first=={(0,0):F(3,8),(0,1):F(-5,2)},"Initial growth")
    return p,rem,projected


def bounds(amp):
    """Norm bounds use absolute coefficients at the edge of the parameter box."""
    p,rem,projected=coefficients()
    def weight(j,a,b):
        return END**j*F(amp)**a*NU**b
    gradient=sum(weight(*key)*sum((abs(i)+abs(j))*abs(v) for (i,j),v in u.items())
                 for key,u in p.items())
    error=sum(weight(*key)*sum(map(abs,u.values()))/(key[0]+1) for key,u in rem.items())
    later=sum(abs(v)*weight(j-1,a,b) for (j,a,b),v in projected.items() if j>=2)
    return gradient,error,later


def check():
    out=[]
    # If 0 <= u < 1, exp(1+u) < 3/(1-u) by the power series.
    for amp,L,R,K,s in ((2,11,F(18,10000),F(10,3),F(13,40)),(3,14,F(36,10000),F(5),F(3,10))):
        g,r,a=bounds(amp)
        need(g<L and r<R and a<F(11,1000),"Remainder bound")
        need(1<=L*END<2 and F(3)/(2-L*END)<=K,"Exponential allowance")
        need(F(3,8)-F(5,2)*NU-F(11,1000)-2*K*R>s,"Separation slope")
        out.append(dict(amplitude=amp, gradient=str(g), scaled_error=str(r), projection_tail=str(a),
                        exponential=str(K), slope=str(s)))
    return out


if __name__=="__main__":
    for item in check():
        print(item)
