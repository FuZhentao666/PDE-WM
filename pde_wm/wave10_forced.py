"""True one-period feedback with additive forcing and action limits.

All exact tests use the actual closed loop. The reference solution z is
advanced separately and is never an input to the controller.
"""
from __future__ import annotations

from fractions import Fraction as F


from pde_wm.wave10_greedy import require

Q=F(9,10)
R=F(1,100)
BOX=F(1,10)
LOAD=(F(1028,1000),F(101,1000),-F(1129,1000))
POLICIES=("greedy","guard","unbounded")


def box_radius(q,period):
    """Return the radius at the inlet of a unit box at this decision."""
    require(isinstance(q,F) and type(period) is int and period>=1,"Need exact rate and period")
    v=abs(q)
    return v*(1-v**(period-1))/(1-v) if v!=1 else F(period-1)


def decision(y,carry,q,fee,bound,guard):
    """Single channel with effective B = 1. carry = q times previous gap.

    The guard retains actions such that the next carry is feasible.
    The current carry is known from commands, even with a noisy y.
    """
    require(fee>=0 and (bound is None or bound>0),"Bad effort or action limit")
    u=-y/(1+2*fee)
    if bound is None:
        return u
    lo,hi=-bound,bound
    if guard:
        require(lo<=carry<=hi,"Prior reset outside action set")
        if q!=0:
            limit=bound/abs(q)
            lo,hi=max(lo,carry-limit),min(hi,carry+limit)
    return min(hi,max(lo,u))


def run(policy,horizon=500):
    """Rational scalar dynamics, costs, optimality, and exact telescoping."""
    require(policy in POLICIES and type(horizon) is int and horizon>=1,"Bad policy or horizon")
    q,r=Q,R
    guarded=policy=="guard"
    bound=None if policy=="unbounded" else BOX
    x=z=d=cost=zero=credit=local=dual=F(0)
    rows=[]
    for i in range(horizon):
        f=LOAD[i%3]
        y=q*x+f
        v=q*d
        # No future drive or untreated state is needed to act.
        u=decision(y,v,q,r,bound,guarded)
        x=y+u
        z=q*z+f
        d=v-u
        require(z==x+d,"Wrong state reference")
        price=x*x/2+r*u*u
        cost+=price
        zero+=z*z/2
        gradient=x+2*r*u
        if not guarded:
            require(not gradient or (bound and abs(u)==bound and gradient*u<0),"Incorrect minimum")
        else:
            require(abs(q*d)<=BOX and abs(u)<=BOX and gradient*d>=0,"Guard did not preserve reset")
        s=y*y/2-price
        require(s>=0,"Worse than local zero")
        local+=s
        dual+=gradient*d
        credit+=(r*(1-q*q)+F(1,2))*d*d
        require(zero-cost==dual+credit+r*(q*d)**2,"Cost identity failed")
        require(policy=="greedy" or zero>=cost,"Safe comparison failed")
        rows.append(dict(policy=policy,period=i+1,drive=float(f),u=float(u),field=float(x),untreated=float(z),
                         carry=float(v),gap=float(d),gain=float(100*(zero-cost)/zero),
                         cost=float(cost),zero=float(zero),saving=float(zero-cost),local=float(s),
                         total_local=float(local),dual=float(dual),credit=float(credit+r*(q*d)**2),
                         feasible=int(abs(v)<=BOX),saturated=int(abs(u)==BOX),
                         sign=int(zero>cost)-int(zero<cost)))
    return rows


def orbit():
    """Exact limiting three-cycle for clipped feedback and zero."""
    q=Q
    states=(F(1,100),F(1,100),-F(102,100))
    controls=(-BOX,-BOX,BOX)
    # Starting at zero adds q^t * BOX*10.2 to the periodic trajectory.
    # The perturbation can only relax the negative drive at every third
    # decision. It is still clipped even at its first occurrence.
    require(states[2]-BOX-q**3*states[2]<-(1+2*R)*BOX,"Third-step saturation")
    z0=sum(f*q**(2-i) for i,f in enumerate(LOAD))/(1-q**3)
    x,z=states[-1],z0
    zero=cost=F(0)
    require(sum(LOAD)==0,"Forcing mean")
    free=[]
    for f,g,u in zip(LOAD,states,controls):
        y=q*x+f
        require(decision(y,F(0),q,R,BOX,False)==u and y+u==g,"Not a clipped periodic orbit")
        x=g
        z=q*z+f
        free.append(str(z))
        cost+=x*x/2+R*u*u
        zero+=z*z/2
    require(z==z0 and cost>zero,"Zero orbit or loss")
    # Both orbits are within 11/10 in absolute value. For each residue,
    # all later triples have a strictly negative total saving.
    start=75
    m=F(11,10)
    require(max(map(abs,(*states,*map(F,free))))<=m,"Wrong orbit bound")
    error=3*m*m*(2*q**(start+1)+q**(2*(start+1)))
    require(error<cost-zero,"Cycle perturbation too large to certify loss")
    return dict(states=list(map(str,states)),untreated=free,commands=list(map(str,controls)),
                triples_after=start,triple_error_upper=float(error),
                zero_per_cycle=str(zero),cost_per_cycle=str(cost),gain_limit=float(100*(zero-cost)/zero))


def spatial(n,steps,horizon=500):
    """Independent integration of the nonlinear vorticity equation.

    The drive is known for the current period. Use a single field value
    for the observed coefficient, then integrate a held physical source.
    Feedback and scoring here use binary64, not the rational path.
    """
    import math
    import torch
    from pde_wm.wave10_galerkin import FourierFlow,embed,project
    k=4
    q,r,b=float(Q),float(R),float(BOX)
    nu=-math.log(q)/(k*k)
    cutoff=n//4
    require(cutoff>=k and 2*cutoff**2*nu/steps<2.7,"Grid or viscosity incompatible")
    flow=FourierFlow(n,cutoff,1/nu,1/steps)
    theta=torch.arange(n,dtype=torch.float64)*(2*math.pi/n)
    mode=math.sqrt(2.)*torch.cos(k*theta)[:,None].expand(n,n)
    load=embed(project(mode[None]*(nu*k*k)/(1-q),cutoff),n)
    w=torch.zeros_like(load).repeat(4,1,1)
    cost=torch.zeros(4,dtype=theta.dtype)
    u=torch.zeros_like(cost)
    carry=0.
    out=[]
    for i in range(horizon):
        f=float(LOAD[i%3])
        y=q*flow.physical(w)[1:,0,0]/math.sqrt(2.)+f
        opt=-y/(1+2*r)
        u[1]=opt[0].clamp(-b,b)
        u[2]=opt[1].clamp(max(-b,carry-b/q),min(b,carry+b/q))
        u[3]=opt[2]
        carry=q*(carry-float(u[2]))
        drive=(u+f)[:,None,None]*load
        for _ in range(steps):
            w=flow.step(w,drive)
        cost+=.5*flow.physical(w).square().mean((-2,-1))+r*u.square()
        out.append(torch.stack((100*(cost[0]-cost[1:])/cost[0],u[1:]),dim=-1))
    return torch.stack(out).numpy()


def box_diagnostics(A,B,R,limits,h):
    """Numerical margins for a fixed plant. A tolerance is not a proof.

    For full column rank B, a zero image residual and nonnegative
    quadratic and box margins are required for all additive drives.
    H=1 needs no condition on the next state, so is excluded here.
    """
    import numpy as np
    A,B,R,limits=(np.asarray(x,dtype=float) for x in (A,B,R,limits))
    require(B.ndim==2 and B.shape[1]>0,"Empty or invalid actuator")
    n,m=B.shape
    require(A.shape==(n,n) and R.shape==(m,m) and limits.shape==(m,) and type(h) is int and h>=2 and
            all(np.isfinite(x).all() for x in (A,B,R,limits)),"Invalid dimensions, values, or horizon")
    require(np.array_equal(R,R.T) and np.linalg.eigvalsh(R)[0]>=0 and np.all(limits>0) and
            np.linalg.matrix_rank(B)==m,"Require independent inputs, nonnegative fee and positive limits")
    G=np.linalg.lstsq(B,A@B,rcond=None)[0]
    residual=np.linalg.norm(A@B-B@G)
    shortfall=np.linalg.eigvalsh(R+.5*B.T@B-G.T@R@G)[0]
    power=np.eye(m)
    radii=np.zeros(m)
    for _ in range(1,h):
        power=power@G
        radii+=np.abs(power)@limits
    require(np.isfinite(radii).all(),"Overflow in reachable set")
    return dict(lift=G,residual=residual,quadratic_margin=shortfall,box_margin=limits-radii)


# A causal variation. Only the period of the signal is known. Noise
# refers to the point measurement divided by the normalized mode value.
NOISE=F(1,50)
LAGGED=("clip","half","quarter","reset","robust")


def soft(x,threshold):
    return max(F(0),x-threshold)+min(F(0),x+threshold)


def lag_action(policy,obs,commands,noise=NOISE):
    """Use only coefficient readings through t-1, own actions, known rate and period."""
    require(policy in LAGGED and len(obs)==len(commands)+1 and noise>=0,"Inconsistent history")
    if len(commands)<3:
        return F(0)
    # For decision t, obs[-1] is x[t-1], and the matched load was
    # applied on the transition from x[t-4] to x[t-3].
    drive=obs[-3]-Q*obs[-4]-commands[-3]
    yhat=Q*obs[-1]+drive
    v=F(0)
    for u in commands:
        v=Q*(v-u)
    if policy in ("reset","robust"):
        threshold=(1+2*Q)*noise if policy=="robust" else 0
        # Minimize the estimated cost plus threshold * |u-v|.
        d=soft(yhat+(1+2*R)*v,threshold)/(1+2*R)
        return v-max(v-BOX,-BOX/Q,min(d,v+BOX,BOX/Q))
    scale=dict(clip=F(1),half=F(1,2),quarter=F(1,4))[policy]
    return scale*decision(yhat,v,Q,R,BOX,False)


def gap_endpoint(policy,z,v,error,radius):
    """Monotone update used by the independent interval proof."""
    k=1+2*R
    if policy in ("reset","robust"):
        center=z+error+2*R*v
        s=radius if policy=="robust" else F(0)
        optimum=(center-min(s,max(-s,center)))/k
        return min(v+BOX,BOX/Q,max(v-BOX,-BOX/Q,optimum))
    scale=dict(clip=F(1),half=F(1,2),quarter=F(1,4))[policy]
    unconstrained=(z+error-v)/k
    return v+scale*min(BOX,max(-BOX,unconstrained))


def enclose(policy,noise=NOISE,horizon=500):
    """Rational outer bounds for EVERY noise sequence under the per-point limit.

    Allowing all errors independently (even those that cannot be generated
    by the lagged estimate) and bounding the effort separately are conservative.
    """
    require(policy in LAGGED and isinstance(noise,F) and noise>=0 and type(horizon) is int and horizon>0,
            "Need exact nonnegative noise and a positive horizon")
    z=lo=hi=lower=upper=zero=F(0)
    radius=(1+2*Q)*noise
    result=[]
    scale={"half":F(1,2),"quarter":F(1,4)}.get(policy,F(1))
    for i in range(horizon):
        z=Q*z+LOAD[i%3]
        zero+=z*z/2
        if i>=3:
            prev,prev_hi=Q*lo,Q*hi
            lo=gap_endpoint(policy,z,Q*lo,-radius,radius)
            hi=gap_endpoint(policy,z,Q*hi,radius,radius)
            require(lo<=hi,"Gap bounds inverted")
            if policy in ("reset","robust"):
                require(Q*max(abs(lo),abs(hi))<=BOX,"Reset left the box")
            saving=lambda d:z*d-d*d/2
            if lo==hi and prev==prev_hi:
                fee=R*(prev-lo)**2
                lower+=saving(lo)-fee
                upper+=saving(hi)-fee
            else:
                lower+=min(saving(lo),saving(hi))-R*(scale*BOX)**2
                upper+=saving(min(hi,max(lo,z)))
        require(lower<=upper,"Cost envelope inverted")
        result.append(dict(policy=policy,period=i+1,gap_low=lo,gap_high=hi,gain_low=100*lower/zero,
                           gain_high=100*upper/zero,zero=zero))
    return result


# Directed integer enclosures of a continuous family of simple feedback
# rules. Every state endpoint is an integer in units of 10^(-12).
SCALE=10**12


def free_intervals(horizon):
    """Outward-rounded untreated reference states from zero."""
    require(type(horizon) is int and horizon>0,"Need positive horizon")
    force=[int(f*SCALE) for f in LOAD]
    require(Q==F(9,10) and BOX==F(1,10) and all(f*SCALE==v for f,v in zip(LOAD,force)),
            "Thresholds use the stated physical example")
    lo=hi=0
    out=[]
    for t in range(horizon):
        lo=9*lo//10+force[t%3]
        hi=-((-9*hi)//10)+force[t%3]
        out.append((lo,hi))
    return out


def clipped_upper(ref,cell,warmup=3):
    """Upper bound on savings of u=clip(-k*y, +/- b) for the full cell.

    cell=(klo,khi,mlo,mhi,M) means k lies in [klo,khi]/M, and
    b in [mlo,mhi]/(10*M). Returns integer bounds on twice the
    saving (upper) and twice the untreated cost (lower). The factor
    SCALE^2 is common to both. The first warmup actions are zero.
    """
    ka,kb,ma,mb,M=cell
    require(type(warmup) is int and 0<=warmup<len(ref),"Invalid start time")
    require(all(type(i) is int for i in cell) and 0<=ka<=kb<=M and 0<=ma<=mb<=M and M>0,
            "Invalid gain or limit rectangle")
    bmin=ma*SCALE//(10*M)
    bmax=-((-mb*SCALE)//(10*M))
    lo=hi=baseline=upper=0
    for t,(a,b) in enumerate(ref):
        baseline+=max(a,-b,0)**2
        if t<warmup:
            continue
        v=9*lo//10
        w=-((-9*hi)//10)
        # For fixed k,limit the gap update is monotone in carry and z.
        # At each endpoint the sign determines the extreme gain and cap.
        lower=min(ka*(a-v),kb*(a-v))//M
        higher=-((-max(ka*(b-w),kb*(b-w)))//M)
        lo=v+max(-bmax,min(bmin,lower))
        hi=w+max(-bmin,min(bmax,higher))
        if lo>hi:
            raise ArithmeticError("Reversed state enclosure")
        # Discard nonnegative effort and use interval distance for the field.
        upper+=max(a*a,b*b)-max(0,a-hi,lo-b)**2
    return upper,baseline


def split(cell):
    ka,kb,ma,mb,M=cell
    return [(i,i+kb-ka,j,j+mb-ma,2*M) for i in (2*ka,ka+kb) for j in (2*ma,ma+mb)]


def certify_caps(target=15,warmup=3):
    """Stop only if every rectangle lies strictly below the target gain."""
    require(type(target) is int and 14<target<=100,"Need a feasible integer bound")
    ref=free_intervals(500)
    live=[(0,1,0,1,1)]
    leaves=visited=depth=0
    area=highest=F(0)
    winner=None
    while live:
        cell=live.pop()
        a,b=clipped_upper(ref,cell,warmup)
        visited+=1
        if a*100>=target*b:
            require(cell[-1]<2**18 and visited<100000,"Inconclusive interval certificate")
            live.extend(split(cell))
            continue
        M=cell[-1]
        leaves+=1
        area+=F(1,M*M)
        depth=max(depth,M.bit_length()-1)
        if a*100>highest*b:
            highest=F(a*100,b)
            winner=cell
    require(area==1 and 3*visited==4*leaves-1 and highest<target and winner,
            "Incomplete continuous baseline check")
    return dict(horizon=500,warmup=warmup,area=str(area),boxes=leaves,evaluated=visited,depth=depth,
                upper_percent=str(highest),worst_enclosure_cell=list(winner),target=target,scale=SCALE)
