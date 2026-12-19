"""Exact tests for uniform guarantees at a fixed scoring horizon.

Run with Python 3.10 or later, no external dependencies. Recover each
quadratic form from scalar trajectory costs by polarization. Compare it
with a separate construction from polynomial coefficients.
"""
from fractions import Fraction as F
from itertools import combinations


def check(ok,reason):
    if not ok:
        raise ArithmeticError(reason)


def sign(v):
    return int(v>0)-int(v<0)


def product(u,v):
    out=[F(0)]*(len(u)+len(v)-1)
    for i,r in enumerate(u):
        for j,s in enumerate(v):
            out[i+j]+=r*s
    return out


def factors(a,skip=None):
    out=[F(1)]
    for i,x in enumerate(a):
        if i!=skip:
            out=product(out,[F(1),-x])
    return out


def moment_form(a,b,r,h):
    """Return coefficient map (without the scalar normalization), divisor, and Hankel form."""
    n=len(a)
    check(n>0 and len(b)==n and len(set(a))==n and all(0<x<1 for x in a)
          and all(x!=0 for x in b) and r>0 and h>=1,"Not distinct active contracting rates")
    base=factors(a)
    changed=base.copy()
    scale=2*r+sum(v*v for v in b)
    transform=[]
    for i in range(n):
        column=[a[i]*b[i]*u for u in factors(a,i)]
        transform.append(column)
        for j,w in enumerate(column):
            changed[j+1]+=b[i]*w/scale
    q=product([F(1),F(0),F(-1)],product(base,changed))
    order=2*h-2
    coeff=[F(1)]
    for j in range(1,order+1):
        coeff.append(-sum(q[k]*coeff[j-k] for k in range(1,min(j+1,len(q)))))
    form=[[coeff[order-i-j] if i+j<=order else F(0) for j in range(n)] for i in range(n)]
    return transform,scale,form


def matrix_from_coefficients(a,b,r,h):
    t,scale,form=moment_form(a,b,r,h)
    n=len(a)
    mapped=[[sum(x*y for x,y in zip(u,v)) for v in form] for u in t]
    return [[sum(x*y for x,y in zip(u,v))/scale for v in t] for u in mapped]


def twice_savings(a,b,r,h,x):
    """Evolve both paths directly. Greedy uses its own entering state."""
    z=list(x)
    net=F(0)
    for _ in range(h):
        z=[ai*zi for ai,zi in zip(a,z)]
        y=[ai*xi for ai,xi in zip(a,x)]
        u=-sum(bi*yi for bi,yi in zip(b,y))/(2*r+sum(v*v for v in b))
        x=[yi+bi*u for yi,bi in zip(y,b)]
        check(sum(v*v for v in x)+2*r*u*u<=sum(v*v for v in y),"Local minimum lost")
        net+=sum(zi*zi-xi*xi for zi,xi in zip(z,x))-2*r*u*u
    return net


def direct(a,b,r,h):
    n=len(a)
    out=[[F(0)]*n for _ in a]
    def run(indices):
        return twice_savings(a,b,r,h,[F(j in indices) for j in range(n)])
    for i in range(n):
        out[i][i]=run((i,))
    for i,j in combinations(range(n),2):
        out[i][j]=out[j][i]=(run((i,j))-out[i][i]-out[j][j])/2
    return out


def inertia(matrix):
    """Positive, negative and zero counts by rational symmetric elimination."""
    n=len(matrix)
    if not n:
        return 0,0,0
    i=next((k for k in range(n) if matrix[k][k]),None)
    if i is None:
        edge=next(((i,j) for i,j in combinations(range(n),2) if matrix[i][j]),None)
        if not edge:
            return 0,0,n
        i,j=edge
        # Replace basis vector i by e_i+e_j to obtain a nonzero diagonal pivot.
        m=[list(row) for row in matrix]
        for k in range(n):
            m[i][k]+=m[j][k]
        for k in range(n):
            m[k][i]+=m[k][j]
        return inertia(m)
    d=matrix[i][i]
    rest=[k for k in range(n) if k!=i]
    smaller=[[matrix[j][k]-matrix[j][i]*matrix[k][i]/d for k in rest] for j in rest]
    p,q,z=inertia(smaller)
    return p+int(d>0),q+int(d<0),z


def verify(a,b,r,h):
    a,b,r=tuple(map(F,a)),tuple(map(F,b)),F(r)
    check(len(a)==len(b),"Wrong input dimension")
    u=direct(a,b,r,h)
    v=matrix_from_coefficients(a,b,r,h)
    check(u==v,"Cost and coefficient matrices differ")
    exact=inertia(u)
    n=len(a)
    active=min(n,2*h-1)
    sub=active if active%2 else active-1
    p,q,z=exact
    check(p>=(sub+1)//2 and q>=sub//2 and z>=n-active and p+q+z==n,"Sign counts disagree")
    # Every odd leading section in polynomial coordinates has the claimed inertia.
    form=moment_form(a,b,r,h)[-1]
    for k in range(1,active+1,2):
        check(inertia([row[:k] for row in form[:k]])==((k+1)//2,k//2,0),"Wrong odd minor")
    return exact


def examples():
    out=[]
    for n in range(1,9):
        a=[F(k+1,n+2) for k in range(n)]
        b=[(-1)**k*(k+1) for k in range(n)]
        for h in (1,2,3,4,5,8):
            out.append((n,h,"mixed",*verify(a,b,F(2,5),h)))
    for r,want in ((F(1,10),(2,0,0)),(F(5,6),(1,0,1)),(F(2),(1,1,0))):
        answer=verify([F(3,4),F(1,4)],[1,1],r,2)
        check(answer==want,"Incorrect two-rate boundary")
        out.append((2,2,"effort_"+str(r),*answer))
    for h in (2,3,7,20,50,100):
        answer=verify([F(1,2),F(1,16),F(1,512)],[1]*3,F(1,100),h)
        out.append((3,h,"viscous",*answer))
    return out


if __name__=="__main__":
    rows=examples()
    print("Exact agreements",len(rows))
    print("rates, horizon, case, positive, negative, null")
    for record in rows[-9:]:
        print(*record)
