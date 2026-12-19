"""Compare integer, quadratic-program, asymptotic and grid calculations on a steady shear."""
from __future__ import annotations

import argparse
import math
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import preview
from scripts.plot_wave10_step import INK,TEAL,GRAY,OCHRE,BLUE,RED,STROKE,save,style
import matplotlib.pyplot as plt

check=preview.check
PRICE=.01
AMP=1/3
HORIZON=500
PREVIEWS=(1,2,4,10,20,42,43,50,100,500)


def coefficients(H):
    """Original unscaled cosine and sine coordinates. The third coordinate is constant."""
    check(isinstance(H,int) and H>=4,"Invalid evaluation horizon")
    r,s=1-2/H,2*math.sqrt(H-2)/H
    initial=np.array([AMP,-AMP/math.sqrt(H-2),1.])
    A=np.array([[r,-s,0.],[s,r,-AMP*(s+(1-r)/math.sqrt(H-2))],[0.,0.,1.]])
    check(np.linalg.norm(A@initial-initial)<1.e-15,"Reference equilibrium")
    return A,initial


def feedback(A,last,terminal=None):
    """One more prediction step at a time. No measurement approximation."""
    check(last>=1,"No planning steps")
    Q=np.diag([1.,1.,0.])
    P=np.zeros_like(A) if terminal is None else terminal.copy()
    for m in range(1,last+1):
        R=P+Q
        v=R[0]@A
        g=-v/(2*PRICE+R[0,0])
        P=A.T@R@A+np.outer(v,g)
        P=.5*(P+P.T)
        yield m,g,P


def direct(A,m):
    """Condense every future state into its initial-state and command coefficients."""
    powers=[np.eye(3)]
    for _ in range(m):
        powers.append(powers[-1]@A)
    X=np.array(powers[1:])[:,:2].reshape(2*m,3)
    impulse=np.array(powers[:-1])[:,:2,0]
    moves=np.zeros((m,2,m))
    for j in range(m):
        moves[j:,:,j]=impulse[:m-j]
    D=moves.reshape(2*m,m)
    G=solve(D.T@D+2*PRICE*np.eye(m),-D.T@X,assume_a="pos")
    return G


def rollouts(A,z,gains,H):
    """All fixed planning horizons have their own histories. Store pre-action states."""
    x=np.tile(z,(len(gains),1))
    initial=[]
    charged=[]
    actions=[]
    for _ in range(H):
        initial.append(x)
        u=(x*gains).sum(1)
        x=x@A.T
        x[:,0]+=u
        actions.append(u)
        charged.append(.5*(x[:,:2]**2).sum(1)+PRICE*u*u)
    return np.array(initial).transpose(1,0,2),np.stack(actions,1),np.stack(charged,1)


def powered(H,gain):
    A,z=coefficients(H)
    M=A.copy()
    M[0]+=gain
    P=M[:2].T@M[:2]+2*PRICE*np.outer(gain,gain)
    remaining=H
    ratio=0.
    state=z.copy()
    while remaining:
        if remaining%2:
            ratio+=state@P@state
            state=M@state
        remaining//=2
        P=P+M.T@P@M
        M=M@M
    return ratio/(H*(z[:2]@z[:2]))


def finite(H,cert,greedy,exact):
    A,z=coefficients(H)
    gains=np.array([g for m,g,_ in feedback(A,H)])
    states,commands,charged=rollouts(A,z,gains,H)
    total=np.cumsum(charged,axis=1)
    base=.5*(z[:2]@z[:2])*np.arange(1,H+1)
    ratios=total/base
    check(np.max(abs(ratios[0]-greedy[:,7]))<1.e-10 and
          np.max(abs(commands[0]-greedy[:,4]))<1.e-13,"Disagreement on exact trajectory")
    all_plans=np.empty((0,3))
    commanded_max=0.
    dense_error=0.
    rows=[]
    for m,low,high,peak in exact:
        j=m-1
        law=gains[j]
        M=A.copy()
        M[0]+=law
        all_plans=np.vstack([law,all_plans@M])
        if m in PREVIEWS:
            benchmark=direct(A,m)
            err=float(np.max(abs(benchmark-all_plans)))
            dense_error=max(dense_error,err)
            check(err<2.e-10 and abs(powered(H,law)-ratios[j,-1])<1.e-9,"Plan mismatch")
        plan_bound=float(np.abs(np.einsum("ik,jk->ij",all_plans,states[j])).max())
        commanded_max=max(commanded_max,plan_bound)
        check(abs(ratios[j,-1]-float(low))<1.e-10 and abs(ratios[j,-1]-float(high))<1.e-10 and
              np.abs(commands[j]).max()<=float(peak)+1.e-12,"Different cumulative charge or command")
        rows.append((m,low,high,peak,plan_bound))
    check(commanded_max<1-1.e-6,"An unconstrained planned action is outside the box")
    # A single optimization and execution of the whole plan. No replanning.
    x=z.copy()
    planned=0.
    for u in direct(A,H)@z:
        x=A@x
        x[0]+=u
        planned+=.5*x[:2]@x[:2]+PRICE*u*u
    check(abs(planned/base[-1]-cert["execute_entire_plan"])<1.e-12,"One-shot plan mismatch")
    # Include the linear terminal charge in twice the value function.
    c=A[:2,:2].T@np.linalg.solve(np.eye(2)-A[:2,:2].T,z[:2])
    P=np.zeros_like(A)
    P[2,:2]=P[:2,2]=c
    P[2,2]=-2*c@z[:2]
    residual=max(abs(g@z) for _,g,_ in feedback(A,H,P))
    check(residual<1.e-12,"Terminal correction did not preserve equilibrium")
    cert["planning"]=dict(dense_horizons=PREVIEWS,dense_error=float(dense_error),
        max_planned_command=commanded_max,terminal_max_first_action=float(residual),
        planned_commands=H*H*(H+1)//2)
    return rows,ratios


def spatial(H,grid,steps):
    """Physical field, FFT differentiation, piecewise-constant forcing, classical RK4."""
    check(grid>=8 and grid%2==0 and steps>=1,"Insufficient resolution")
    A,z=coefficients(H)
    mult=complex(A[0,0],A[1,0])
    rate=np.log(mult)
    scale=rate/np.expm1(rate)
    nu=-rate.real
    speed=rate.imag
    y=np.arange(grid)*2*np.pi/grid-speed
    k=np.fft.rfftfreq(grid,1./grid)
    linear=-nu*k*k-1j*speed*k
    linear[-1]=linear[-1].real
    def wave(coef):
        return np.sqrt(2.)*(coef.real*np.cos(y)+coef.imag*np.sin(y))
    force=wave(scale*complex(A[0,2],A[1,2]))
    actuator=wave(scale)
    x=np.tile(wave(complex(z[0],z[1])),(2,1))
    def step(field):
        return (np.fft.irfft(np.fft.rfft(field)*linear,n=grid)+load)/steps
    total=np.zeros(2)
    results=[]
    for j in range(1,H+1):
        # Index zero is at -U. No access to another point or the drive.
        u=-abs(mult)*x[1,0]/np.sqrt(2.)/(1+2*PRICE)
        load=np.stack([force,force+u*actuator])
        for _ in range(steps):
            k1=step(x)
            k2=step(x+k1/2)
            k3=step(x+k2/2)
            k4=step(x+k3)
            x=x+(k1+2*k2+2*k3+k4)/6.
        total+=.5*(x*x).mean(1)
        total[1]+=PRICE*u*u
        results.append((u,*total,total[1]/total[0]))
    return np.array(results)


def limit(m):
    D=np.eye(m)-np.eye(m,k=-1)
    P=np.eye(m)+2*PRICE*D.T@D
    v=np.linalg.solve(P,np.eye(m)[0])
    k=2*PRICE*v[0]
    beta=4*PRICE*v[-1]+2*v@np.arange(m-1,-1,-1)
    gamma=1+beta/(1-k)
    return (1+math.expm1(-2*gamma)/gamma-math.expm1(-4*gamma)/(4*gamma))/(gamma**2)


def growing():
    rows=[]
    for H in (500,10000,1000000,100000000):
        fixed=(1,2,4,10,20)
        growing=[(float(c),round(c*math.sqrt(H))) for c in (.1,.25,.5,.75,1.,1.5,2.)]
        slow=[(float(b),max(1,round(H**b))) for b in (.25,1/3)]
        todo=set(fixed)|{m for _,m in growing+slow}
        A,_=coefficients(H)
        binary={m:powered(H,g) for m,g,_ in feedback(A,max(todo)) if m in todo}
        decimal=preview.precise(H,todo)
        check(all(abs(float(decimal[m])-binary[m])<=1.e-8*float(decimal[m]) for m in todo),
              "Double-precision propagation differs from decimal solution")
        costs={m:float(v) for m,v in decimal.items()}
        for group,cases in (("fixed",[(m,m) for m in fixed]),("sqrt",growing),("subroot",slow)):
            for parameter,m in cases:
                actual=costs[m]
                if group=="fixed":
                    predicted=limit(m)*H
                elif group=="sqrt":
                    predicted=1/math.tanh(2*parameter)**2
                else:
                    predicted=H/(4*m*m)
                relative=actual/predicted-1
                check(math.isfinite(actual) and actual>0,"Nonfinite powered calculation")
                if H==100000000:
                    check(abs(relative)<(.025 if group=="subroot" else .002),"Unexpected scaling")
                rows.append((H,group,parameter,m,actual,predicted,relative))
    return rows


def curves(axes,ratios,scaling,small=False):
    """Three distinct comparisons. Axes label plant time and planned time separately."""
    from matplotlib.ticker import NullLocator
    H=ratios.shape[0]
    check(ratios.shape==(H,H) and H==500,"Wrong example")
    left,middle,right=axes
    label=7.7 if small else 9
    tick=7.4 if small else 8.8
    for ax in axes:
        ax.tick_params(labelsize=tick,length=2.7,pad=3)
        ax.grid(axis="y",lw=.48)
    for ax in (left,right):
        ax.set_yscale("log")
        ax.axhline(1,color=INK,ls=(0,(3,2)),lw=.9)
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
    left.set_xlim(.94,H*1.2)
    left.set_ylim(.012,315)
    left.set_xticks([1,5,20,100,500],["1","5","20","100","500"])
    left.set_yticks([.02,.1,1,10,100],["0.02","0.1","1","10","100"])
    left.set_xlabel("Decisions scored",fontsize=label)
    left.set_ylabel("Cost relative to zero",fontsize=label)
    for m,color,fmt in ((1,RED,"-"),(2,OCHRE,"--"),(10,TEAL,"-."),(50,BLUE,"-")):
        left.plot(range(1,H+1),ratios[m-1],color=color,ls=fmt,lw=1.4,label=f"{m} step"+("s" if m>1 else ""))
    left.plot(20,ratios[0,19],"o",color=RED,ms=4,mec="white",mew=.65)
    left.legend(ncol=1,loc="upper left",frameon=False,borderaxespad=.2,fontsize=tick-.3,
                labelspacing=.25,handlelength=1.65)
    middle.axhline(0,color=INK,ls=(0,(3,2)),lw=.9)
    x=np.arange(39,76)
    gain=100*(1-ratios[x-1,-1])
    middle.plot(x,gain,color=TEAL,lw=1.55)
    middle.set_xlim(38,76)
    middle.set_ylim(-.126,.095)
    middle.set_xticks([40,50,60,70])
    middle.set_yticks([-.10,-.05,0,.05],["−0.10","−0.05","0","+0.05"])
    middle.set_ylabel("Gain at 500 (%)",fontsize=label)
    middle.set_xlabel("Prediction horizon",fontsize=label)
    for i in (43,50):
        y=100*(1-ratios[i-1,-1])
        middle.scatter(i,y,s=22,color=TEAL,edgecolors="white",linewidths=.65,zorder=4)
        middle.annotate(str(i),(i,y),xytext=((7,-13) if i==43 else (0,5)),
                        textcoords="offset points",ha="center",size=tick,color=INK)
    c=np.geomspace(.087,2.1)
    right.plot(c,1/np.tanh(2*c)**2,color=INK,lw=1.2,label="Limit")
    for size,col,marker in ((500,RED,"o"),(10000,OCHRE,"s"),(1000000,BLUE,"^")):
        pts=[(u,v) for H,k,u,m,v,*_ in scaling if H==size and k=="sqrt"]
        horiz,values=zip(*pts)
        right.plot(horiz,values,marker,ms=(4.7 if small else 5.2),mfc="white" if size<1000000 else col,
                   color=col,label=f"{size:,}",mew=.9)
    right.set_ylim(.80,62)
    right.set_xlim(.077,2.5)
    right.set_xticks([.1,.25,.5,1.,2.],["0.1","0.25","0.5","1","2"])
    right.set_yticks([1,2,5,10,20,50],["1","2","5","10","20","50"])
    right.set_ylabel("Cost relative to zero",fontsize=label)
    right.set_xlabel(r"Target  $m/\sqrt{H}$",fontsize=label)
    right.legend(fontsize=tick-.5,frameon=False,loc="upper right",borderaxespad=.12,labelspacing=.25,handlelength=1.2)
    for tag,ax in zip(("A   Replanning","B   Near the crossing","C   Varying the plant"),axes):
        ax.set_title(tag,pad=8,loc="left",fontsize=(8.7 if small else 11))


def draw(out,ratios,scaling):
    style()
    fig,axes=plt.subplots(1,3,figsize=(12.3,5.35))
    fig.subplots_adjust(left=.066,right=.977,bottom=.27,top=.737,wspace=.34)
    fig.text(.032,.908,"How much of the future must an exact controller see?",size=17,weight="bold")
    fig.text(.033,.848,"A steady drive holds the untreated shear at equilibrium. Every controller knows the dynamics exactly and recomputes a plan at each decision.",
             size=9.5,color=GRAY)
    curves(axes,ratios,scaling)
    fig.text(.033,.118,"A and B use one fixed system. The one-step rule first loses after 20 decisions. Planning 43 steps is the first to improve on zero at 500.",
             size=9,color=GRAY)
    fig.text(.033,.066,"C changes the viscosity and rotation with the scoring horizon H. The prediction horizon m is rounded to the nearest integer. The line shows the limiting ratio.",
             size=9,color=GRAY)
    save(fig,out,"preview")


def write_csv(path,labels,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(labels.split())
        w.writerows(rows)


def main(results):
    H=HORIZON
    cert,greedy,exact=preview.certify(H)
    greedy=np.array(greedy)
    table,ratios=finite(H,cert,greedy,exact)
    cert["grids"]=[]
    for grid in (16,32):
        for steps in (4,8,16,32):
            measured=spatial(H,grid,steps)
            delta=np.max(np.abs(measured-greedy[:,[4,2,1,7]]),axis=0)
            print("Grid, steps",grid,steps,"maximum errors",delta,flush=True)
            tolerances=np.array([1.e-9,2.e-12,2.e-5,6.e-7])
            tolerances[[0,2,3]]*=(4/steps)**4
            check((delta<tolerances).all(),"Spatial disagreement with the analytical model")
            cert["grids"].append(dict(grid=grid,steps=steps,command_tol=tolerances[0],
                zero_tol=tolerances[1],greedy_tol=tolerances[2],ratio_tol=tolerances[3]))
    scaling=growing()
    folder=results/"wave10_archive/theory"
    folder.mkdir(exist_ok=True,parents=True)
    (folder/"preview.json").write_text(json.dumps(cert,indent=2,allow_nan=False)+"\n",
                                       encoding="utf8",newline="\n")
    write_csv(folder/"preview.csv","lookahead ratio_lower ratio_upper executed_upper max_planned",table)
    write_csv(folder/"preview_scaling.csv","horizon scaling parameter lookahead ratio equivalent relative_error",scaling)
    traces=[(int(t[0]),*t[1:],*(ratios[m-1,j] for m in PREVIEWS[1:])) for j,t in enumerate(greedy)]
    write_csv(folder/"preview_paths.csv","period greedy untreated local command cosine minus_root_n_sine ratio1 "
              +"tracking terminal "+" ".join(f"ratio{m}" for m in PREVIEWS[1:]),traces)
    draw(results/"wave10_figures",ratios,scaling)
    print("Receding control",cert["ratio"],cert["first_below"],cert["best"],"one plan",cert["execute_entire_plan"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results",type=Path,default=ROOT/"results")
    main(cli.parse_args().results)
