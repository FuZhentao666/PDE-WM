"""Exact witnesses and an upper certificate for two inspected periods at horizon 500."""
from __future__ import annotations

import csv
from fractions import Fraction as F
from pathlib import Path

H=500
B=F(62499,62500)
RHO=F(1,100)
C=1+2*RHO
SCALE=10**12
LOW,HIGH=F("476.5236516"),F("476.5236519")
LO_SUM,HI_SUM=F("478.7293811"),F("478.7293813")
OPT_LOW,OPT_HIGH=F("448.6740157"),F("448.6740160")
FIELDS=("period","margin","inspection","gap","older","pulse")
TURNS=(
    (853197221,431599016),(687517846,583063536),(495243148,411716867),
    (299022922,171325389),(160352236,52800969),(81935386,15439114),
    (41249331,5457200),(20674461,2918418),(10345210,2281658),
    (5171842,2122678),(2583636,2083071),(1289787,2073219),
    (643446,2070772),(320795,2070165),(159851,2070015),
    (79650,2069977),(39763,2069968),(20045,2069966),
    (10516,2069965),(6348,2069965),(1859,2069965))


def need(ok,message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="ascii",newline="") as f:
        r=csv.reader(f)
        need(tuple(next(r))==FIELDS,"Incorrect multiplier columns")
        values=[]
        for i,row in enumerate(r,1):
            need(len(row)==6 and int(row[0])==i,"Multiplier schedule is incomplete")
            values.append(tuple(F(int(u),SCALE) for u in row[1:]))
        need(len(values)==H,"Wrong horizon")
    return values


def form(row,following,last=False,optimal=False):
    """Residual after subtracting the constraints. Coordinates are (z,p,w,r)."""
    lam,h,a,d,g=row
    _,_,aj,dj,gj=following
    need(min(row)>=0 and (lam==0 if last else lam>=1),"Invalid nonnegative multipliers")
    def evaluate(z,p,w,r):
        y=z-p
        x=y-r
        local=(OPT_HIGH if optimal else HIGH)*z*z-x*x-lam*x*r+2*RHO*(lam-1)*r*r
        test=-h*(y*(p-w) if optimal else (z-w)**2-y*y)
        current=a*p*p+d*w*w+g*(p-w)**2
        later=B*(aj*(p+r)**2+dj*p*p+gj*r*r)
        return local+test+current-later
    return evaluate


def positive(q,indices):
    """Polarize on the allowed coordinates and check all rational LDL pivots."""
    e=[[int(i==j) for i in range(4)] for j in indices]
    diag=[q(*u) for u in e]
    n=len(e)
    a=[[(q(*(x+y for x,y in zip(u,v)))-diag[i]-diag[j])/2 for j,v in enumerate(e)]
       for i,u in enumerate(e)]
    need(all(a[i][i]==diag[i] for i in range(n)),"Invalid polarization")
    pivots=[]
    for j in range(n):
        t=a[j][j]
        need(t>0,"Nonpositive certificate pivot")
        pivots.append(t)
        for k in range(j+1,n):
            for m in range(j+1,n):
                a[k][m]-=a[k][j]*a[j][m]/t
    return pivots


def upper(weights,optimal=False):
    need(len(weights)==H and not any(weights[0][1:]) and not any(weights[1][3:]),"Nonexistent comparisons")
    pivots=[]
    for i,row in enumerate(weights):
        following=weights[i+1] if i<H-1 else (F(0),)*5
        q=form(row,following,i==H-1,optimal)
        keep=[j for j,present in enumerate((True,i>=1,i>=2,i<H-1)) if present]
        pivots+=positive(q,keep)
    need(len(pivots)==4*H-4,"Wrong number of pivots")
    return len(pivots),min(pivots)


def moments(n,b=B):
    """First three weighted moments of j=0,...,n-1."""
    s0=(1-b**n)/(1-b)
    s1=(b*s0-n*b**n)/(1-b)
    s2=(2*b*s1+b*s0-n*n*b**n)/(1-b)
    return s0,s1,s2


def lower(turns=TURNS):
    """Remove the common factor q^(t-1). Track the gap in the moving input frame."""
    length=1+len(turns)
    need(1<length<H,"Incorrect turn count")
    h=F(1,2)-F(1,10**10)
    r=F(3,20)
    p,v=r,F(0)
    den,num=(C*r)**2,C*(C-1)*r*r
    largest=r
    for i,(angle,transverse) in enumerate(turns,1):
        k=F(angle,10**9)
        z=F(transverse,10**9)
        co=(1-k*k)/(1+k*k)
        si=2*k/(1+k*k)
        a,b=-h*r,z-v
        need(co**2+si**2==1 and 2*a*r+r*r>0,"Missed next charge")
        den+=B**i*((p+a)**2+z*z)
        r=(a*co+b*si)/C
        need(0<r<1,"Degenerate or over-limit greedy action")
        largest=max(largest,r)
        num+=B**i*(a*a+b*b-C*r*r)
        p,v=co*p+si*v+r,co*v-si*p
    # Keep the last input direction and a positive command magnitude through the end.
    delta=F(1,10**13)
    need(2*C*delta*r+r*r>0 and 2*C*delta**2+delta**2>0,"Tail comparison failed")
    z=-v/(HIGH-1)
    m0,m1,m2=moments(H-length)
    den+=B**length*(m0*((p+C*delta)**2+z*z)+2*(p+C*delta)*delta*m1+delta**2*m2)
    num+=B**length*m0*((z-v)**2+C*(C-1)*delta**2)
    need(0<LOW*den<num<HIGH*den,"Strict lower example misses the bracket")
    return num/den,largest


def cumulative():
    """A single pulse attains the full-margin bound and still clears the two-period sum."""
    a=1/C
    p=1-a
    Q=B*moments(H-1)[0]
    poly=lambda k:(k-p)*(k-1)-a*a*Q*k
    need(poly(LO_SUM)<0<poly(HI_SUM) and poly(F(1))<0,"Greater root bracket failed")
    Lmax=B*moments(H-2)[0]*LO_SUM/(LO_SUM-1)
    # D and the difference of the two scalar Bellman coefficients times D.
    # At fixed k, that difference times D is concave in L. Bound both endpoints.
    for L in (F(0),Lmax):
        d=LO_SUM-p-a*a*L
        t=L+HI_SUM/(HI_SUM-1)-p-p*p*L
        need(d>0 and t*d>(p-a*p*L)**2,"Unexpected earlier switch")
    need(C>B*(1+2/(LO_SUM-1)),"The first pulse fails the second cumulative check")
    return LO_SUM,HI_SUM


def rotation(half):
    c=(1-half*half)/(1+half*half)
    s=2*half/(1+half*half)
    need(c*c+s*s==1,"Bad rotation")
    return c,s


def turns():
    with Path(__file__).with_name("two_turns.csv").open(encoding="ascii",newline="") as f:
        r=csv.reader(f)
        need(next(r)==["period","angle","transverse"],"Wrong schedule")
        schedule=[]
        for i,(j,a,b) in enumerate(r,2):
            need(i==int(j),"Skipped turn")
            schedule.append((F(int(a),10**10),F(int(b),10**10)))
    need(len(schedule)==47,"Wrong number of turns")
    return schedule


def simultaneous(guarded):
    """The strongest inspection requires a nonpositive derivative of the next charge at full amplitude."""
    mu=OPT_HIGH/(OPT_HIGH-1)
    scale=C+F(1,10**6) if guarded else C
    r=F(54,1000)
    u,v=r,F(0)
    den=(scale*r)**2
    num=den+(C-2*scale)*r*r
    least=(scale-C)*r*r
    # In the previous input frame, y=(0,b). The previous action also minimizes this free energy.
    for i,(k,b) in enumerate(turns(),1):
        co,si=rotation(k)
        r=b*si/scale
        need(0<r<1 and 0<b<1,"Invalid rotated input")
        den+=B**i*(u*u+(b+v)**2)
        num+=B**i*(b*b+(C-2*scale)*r*r)
        least=min(least,B**i*(scale-C)*r*r)
        u,v=co*u+si*v+r,co*v-si*u
    t=-v*mu
    need(0<t<1,"Unexpected free field")
    den+=B**48*(u*u+(v+t)**2)
    mass=B**49*moments(H-49)[0]
    if not guarded:
        # From period 49 on, use a third input direction perpendicular to the original plane.
        num+=B**48*t*t+mass*mu*mu*(u*u+v*v)
        den+=mass*(mu-1)**2*(u*u+v*v)
        need(OPT_LOW*den<num<OPT_HIGH*den,"Simultaneous optima miss bracket")
        return num/den,F(0)
    # With a bounded proposal ray, the same near-extreme loss is possible in the plane.
    rate=F(105,100)
    co,si=rotation(F(3,20000))
    co=-co
    r=t*si/rate
    need(0<r<1,"Invalid reverse turn")
    least=min(least,B**48*(rate-C)*r*r)
    num+=B**48*(t*t+(C-2*rate)*r*r)
    u,v=u+co*r,v+si*r
    delta=F(1,5000)
    w2=u*u+v*v-delta*delta/4
    need(w2>0 and mu**2*w2+(rate*delta)**2<1,"Wrong final radius")
    need(-mu*(u*co+v*si)>(rate-mu/2)*delta,"Wrong sign at final change of axis")
    cosine=(4*w2-delta**2)/(4*w2+delta**2)
    need((rate-mu/2)*cosine>mu/2,"Wrong tail derivative")
    num+=mass*(mu**2*w2+((rate-1)**2+C-1)*delta**2)
    den+=mass*((mu-1)**2*w2+(rate-F(1,2))**2*delta**2)
    least=min(least,B**(H-1)*(rate-C)*delta**2)
    need(least>F(1,10**9) and F("448.64919")*den<num<F("448.64920")*den,"Margin or ratio failed")
    return num/den,least


def run():
    pivots,smallest=upper(read(Path(__file__).with_suffix(".csv")))
    value,largest=lower()
    lo,hi=cumulative()
    opt_n,opt_pivot=upper(read(Path(__file__).with_name("two_optima.csv")),True)
    target,_=simultaneous(False)
    guarded,least=simultaneous(True)
    print("Two simultaneous optima",float(target),"upper",float(OPT_HIGH))
    print("Guarded ray",float(guarded),"least margin surplus",float(least))
    print("Separate charges",float(LOW),"<",float(value),"< optimum <=",float(HIGH))
    print("Positive rational pivots",pivots,"smallest",float(smallest),"maximum scaled command",float(largest))
    print("Two cumulative checks",float(lo),"< optimum <",float(hi))
    return dict(periods=H,squared_contraction=str(B),price=str(RHO),turns=len(TURNS),pivots=pivots,
                other_pivots=opt_n,other_smallest_pivot=float(opt_pivot),
                optimum_low=float(OPT_LOW),optimum_high=float(OPT_HIGH),joint_example=float(target),
                guarded=float(guarded),least_slack=float(least),
                smallest_pivot=float(smallest),separate_low=float(LOW),separate_high=float(HIGH),
                example=float(value),largest_scaled_command=float(largest),
                cumulative_low=float(lo),cumulative_high=float(hi))


if __name__=="__main__":
    run()
