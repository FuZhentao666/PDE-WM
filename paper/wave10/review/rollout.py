"""Exact finite checks for a pulse followed by zero versus zero from the same state."""
from __future__ import annotations


def check(condition,message):
    if not condition:
        raise ValueError(message)


def bracket(n,d,places=17):
    check(d>0,"Positive denominator required")
    m=10**places
    def decimal(k):
        a,b=divmod(abs(k),m)
        return ("-" if k<0 else "")+str(a)+"."+str(b).zfill(places)
    return [decimal(k) for k in ((m*n)//d,-((-m*n)//d))]


def path(N,H,c):
    """Carry the integer numerators of 3*x1 and 3*sqrt(N-2)*x2 and their shared denominator."""
    check(isinstance(c,int) and N>=4 and H>=1,"Bad shear parameters")
    n=N-2
    scale=51*N
    x,y,d=1,c,1
    total=0
    for t in range(1,H+1):
        # Free successor and updated common denominator.
        X=N*d+n*(x-d)-2*(y-c*d)
        Y=N*c*d+2*n*(x-d)+n*(y-c*d)
        x,y,u,d=X,51*Y,-50*X,d*scale
        check(0<51*x*50<=102*d and abs(u)*50<=100*d,"Command outside derived bounds")
        stage=n*(x*x+u*u//50)+y*y
        total=total*scale**2+stage
        ref=(n+c*c)*d*d
        # 18*n*d^2 times the stage charge includes the effort.
        yield t,x,y,u,d,stage,total,ref


def factors(N,H,c):
    """Affine signs in the incoming first coordinate. Lag zero includes the effort price."""
    n=N-2
    A,B,S,Q=1,0,1,1
    cum=der=lin=0
    for j in range(H):
        den=102*n*S*S
        offset=102*((n*A+c*B)*S-n*Q)
        slope=(51 if j==0 else 52)*n*Q
        end=0 if j==0 else 2*n*Q
        cum=N*N*cum+slope
        der=N*N*der+end
        lin=N*N*lin+offset
        yield slope,end,offset,cum,der,lin,den
        A,B=n*A-2*B,2*n*A+n*B
        S*=N
        Q*=N*N-4


def sign_table(N,H,c,rows):
    """Test savings and slopes at the constrained optimum, separately for every feasible pair."""
    out=[]
    # Use short integer enclosures to avoid repeated products of large numerators.
    # Ambiguity, including exact equality, goes back to the original integers.
    grid=1<<96
    saved=[(t,51*x,d,(51*x*grid)//d) for t,x,_,_,d,*_ in rows]
    for j,(slope,der,offset,S,D,L,den) in enumerate(factors(N,H,c)):
        n=H-j
        counts=[0]*4
        first=[None]*4
        b,z=offset*grid,L*grid
        for t,y,d,lo in saved[:n]:
            def sign(a,v,c):
                x=a*lo+v
                if x>0 or x+a<0:
                    return x
                return a*y+c*d
            # Positive factors removed. For a concave benefit the final slope controls monotonicity.
            ok=(sign(slope,b,offset)>0,sign(der,b,offset)>=0,sign(S,z,L)>0,sign(D,z,L)>=0)
            for i,value in enumerate(ok):
                if value:
                    counts[i]+=1
                elif first[i] is None:
                    first[i]=t
        out.append((j+1,n,*counts,*first))
    return out


def verify(N=500,H=500,c=23):
    rows=list(path(N,H,c))
    tests=sign_table(N,H,c,rows)
    sizes=tuple(next((r[0]-1 for r in tests if r[2+i]!=r[1]),H) for i in range(4))
    check(sum(r[1] for r in tests)==H*(H+1)//2,"Missing comparison")
    cheaper=[t for t,_,_,_,_,_,v,z in rows if v<t*z]
    higher=[t for t,_,_,_,_,_,v,z in rows if v>t*z]
    worse=[t for t,_,_,_,_,v,_,z in rows if v>z]
    last,x,y,u,d,stage,total,z=rows[-1]
    n=N-2
    min_index=min(range(H),key=lambda j:rows[j][1]/rows[j][4])
    x0,d0=rows[min_index][1],rows[min_index][4]
    check(all(x*d0>=x0*d for _,x,_,_,d,*_ in rows),"Inexact minimizer")
    # With x/D = 3*post-action cosine and Y=51*x/D, the saving is 50*51*(x/D)^2/18.
    result=dict(N=N,H=H,c=c,comparisons=H*(H+1)//2,
                first_paid_loss=min(worse,default=None),first_prefix_loss=min(higher,default=None),
                losing_prefixes=len(higher),winning_prefixes=len(cheaper),
                min_local=bracket(50*51*x0*x0,18*d0*d0),min_index=min_index+1,
                charged=bracket(total,18*n*d*d),untreated=bracket(z*H,18*n*d*d),
                ratio=bracket(total,z*H),always_pointwise=sizes[0],pointwise_monotonic=sizes[1],
                always_summed=sizes[2],sum_monotonic=sizes[3])
    if (N,H,c)==(500,500,23):
        check(sizes==(18,18,28,28) and worse[0]==31 and higher==list(range(48,501)),
              "Changed crossing or local window")
        check(total>76*H*z and total<77*H*z,"Incorrect total")
    if (N,H,c)==(500,500,-1):
        check(sizes==(1,1,2,1) and higher==list(range(20,501)),"Different equilibrium comparison")
    return result,rows,tests


if __name__=="__main__":
    for shift in (23,-1):
        cert,_,_=verify(c=shift)
        print(cert)
