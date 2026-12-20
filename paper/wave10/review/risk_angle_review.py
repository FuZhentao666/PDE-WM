"""Independent read path and exact scalar integration of the continuous-phase enclosures."""
import argparse
from fractions import Fraction as F
import gzip
import hashlib
import json
from math import comb
from pathlib import Path
import numpy as np

if __package__:
    from . import risk_angle as a, risk_tables as rt, risk_registration as rr, risk_work as rw
    from .risk_scan_review import fingerprint
else:
    import risk_angle as a, risk_tables as rt, risk_registration as rr, risk_work as rw
    from risk_scan_review import fingerprint

REV="8a0e13a7d1a595969a1e7b209780a742d7fcf8c2"
GROUPS={"initial":[-1],"edges":[0,63],"cells":list(range(1,63))}
SPLIT=256
Z,need=a.Z,rt.require


def study(root):
    p=Path(root)/"angle"
    meta=json.loads((p/"manifest.json").read_bytes())
    need(meta["n"]==65 and meta["initial"]==a.SOURCE and meta["source"]==REV and
         rt.sha(p/"prefix.npy")==meta["field"] and rt.sha(p/"audit.json.gz")==meta["data"],"file identity")
    obj=json.loads(gzip.decompress((p/"audit.json.gz").read_bytes()))
    panel,traces=obj["panel"],obj["traces"]
    need(rr.digest(traces)==meta["content"] and rr.digest(panel)==meta["panel"] and set(panel)==set(GROUPS)
         and [t["cell"] for t in traces]==list(range(-1,64)),"family receipt")
    q=a.phase.read(Path(root)/"flux_demo"/"jets.npz","jets")
    seq=a.sequence_of(q)
    w=np.load(p/"prefix.npy",allow_pickle=False)
    first=a.check(traces[0],-1)
    a.verify_field(w,first)
    lifted=np.zeros((2,3,2,64,64),dtype=np.int64)
    lifted[:,0]=w[:,0]
    inherited=a.emit(82,lifted,first["radii"],first["poly"]+[0]*4,first["error"])
    parent=None
    source={}
    for name in ("risk_integer.py","risk_angle.py","risk_velocity.py","risk_rkguard.py"):
        raw=Path(__file__).with_name(name).read_bytes().replace(b"\r\n",b"\n")
        # The immutable Windows git archive was expanded on Linux with CRLF.
        source[name]=hashlib.sha256(raw.replace(b"\n",b"\r\n")).hexdigest()
    items=[]
    for g,indices in GROUPS.items():
        group=panel[g]
        need(len(group["jobs"])==len(indices) and any(z.split()[0]=="0" for z in group["exits"].values()),
             "parent incomplete")
        for index,(j,job) in enumerate(zip(indices,group["jobs"])):
            info=job["info"]
            c=info["config"]
            rw.check_attempt(dict(job,config=c),REV)
            attempt=job["attempts"][-1]
            need(job["job"]==f"{g}_{index:04d}_{rr.digest(c)[:10]}" and attempt["parent_exit"]["code"]==0
                 and attempt["pid"]==attempt["parent_exit"]["pid"] and info["source_code"]==source,"job source")
            need(c["env"]=="jets" and c["source"]==a.SOURCE and c["cell"]==j and c["stage"]==g and
                 c["parent"]==parent and c["first"]==83 and c["last"]==91 and c["start"]==63 and
                 c["scheme"]=="low" and c["degree"]==2*int(j>=0) and c["horizon"]==100 and
                 c["role"]=="angle_development" and c["backend"]=="cpu","input contract")
            d=traces[1+j]
            raw=json.dumps(d,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
            arrays=dict(trace=fingerprint(np.frombuffer(raw,dtype=np.uint8)))
            if j<0:
                arrays["prefix"]=fingerprint(w)
                parent=dict(job=job["job"],revision=REV,attempt=attempt["attempt"],
                            config=rr.digest(c),records=attempt["records"],summary=attempt["summary"])
            else:
                rad=a.center(seq,j)[1]
                target=(rad+F(1,2**126))**3*Z/6
                need(d["gap"]==-((-target)//1) and d["parent"]==first["state"]
                     and d["trace"][0]==inherited,"prefix transfer")
            need(info["receipt"]==rr.digest(d) and info["output_ids"]==arrays,"output id")
            t=a.check(d,j)
            items.append(dict(job=job["job"],cell=j,steps=d["steps"],attempts=len(job["attempts"]),
                              seconds=sum(x["seconds"] for x in job["attempts"]),last=t["t"],
                              largest=max(max(y["radii"]) for y in d["trace"])/Z,
                              error=t["error"]/Z,trace_id=info["receipt"]))
    return q,traces,items


def decimal(q,upper=False):
    """Format an exact rational bound, rounding outward to a billionth."""
    n=10**9
    val= -((-q*n)//1) if upper else (q*n)//1
    return ("-" if val<0 else "")+str(abs(val)//n)+"."+str(abs(val)%n).zfill(9)


def enclosure(poly,error,b=SPLIT):
    """Over [(s-1)/b,(s+1)/b], expand P((s+u)/b) exactly, |u|<=1."""
    need(len(poly)==5 and error>=0 and b>0,"bad polynomial bounds")
    for j in range(b):
        s=2*j+1-b
        coeff=[sum(poly[i]*comb(i,k)*s**(i-k)*b**(4-i) for i in range(k,5)) for k in range(5)]
        rad=error*b**4+sum(abs(y) for y in coeff[1:])
        yield coeff[0]-rad,coeff[0]+rad


def average(poly,error):
    c=15*poly[0]+5*poly[2]+3*poly[4]
    return F(c-15*error,15*Z),F(c+15*error,15*Z)


def integrate(pieces,scale,mean):
    """Bounds for a predictor with full information except the remaining continuous angle."""
    n=len(pieces)
    need(n>0 and scale>0 and all(l<=u for l,u in pieces),"intervals")
    lo,hi=mean
    den=n*scale
    ptilde=sum(x>0 for x,y in pieces)
    ntilde=sum(y<0 for x,y in pieces)
    p0,p1=F(ptilde,n),1-F(ntilde,n)
    def positive(intervals):
        x=sum(max(r,0) for r,s in intervals)
        y=sum(max(s,0) for r,s in intervals)
        return F(x,den),F(y,den)
    paid=positive(pieces)
    saved=positive([(-y,-x) for x,y in pieces])
    # Use the signed expectation to tighten both one-sided moments.
    paid=(max(paid[0],lo+saved[0]),min(paid[1],hi+saved[1]))
    saved=(max(saved[0],paid[0]-hi),min(saved[1],paid[1]-lo))
    # For the lower absolute risk, minimize distance to the intervals.
    # For the upper one, take the median of their centers and maximize within each.
    median=sorted(v for t in pieces for v in t)[n-1]
    twice=sorted(x+y for x,y in pieces)[n//2]
    mae=F(sum(max(x-median,median-y,0) for x,y in pieces),den),F(
        sum(max(2*y-twice,twice-2*x) for x,y in pieces),2*den)
    sq=lambda x,y:max(0,x,-y)**2
    moment_min=F(sum(sq(x,y) for x,y in pieces),den*scale)
    moment_max=F(sum(max(x*x,y*y) for x,y in pieces),den*scale)
    variance=max(0,moment_min-max(lo**2,hi**2)),moment_max-sq(lo,hi)
    mid=F(1,2)
    brier=lambda p:p*(1-p)
    err=lambda p:min(p,1-p)
    clamp=max(p0,min(p1,mid))
    metrics=dict(positive_mass=(p0,p1),negative_mass=(1-p1,1-p0),unresolved=(F(n-ptilde-ntilde,n),)*2,
                 mean_D=(lo,hi),pulse_regret=paid,zero_regret=saved,
                 best_regret=tuple(min(x,y) for x,y in zip(paid,saved)),
                 best_sign_error=(min(err(p0),err(p1)),err(clamp)),best_mae=mae,best_mse=variance,
                 best_brier=(min(brier(p0),brier(p1)),brier(clamp)))
    need(all(x<=y for x,y in metrics.values()),"contradictory bounds")
    return metrics


def calculate(traces,split=SPLIT):
    need([x["cell"] for x in traces]==list(range(-1,64)),"quadrature domain")
    pieces=[]
    cells=[]
    low=high=F(0)
    scale=Z*split**4
    for d in traces[1:]:
        i=d["cell"]
        t=d["trace"][-1]
        P,E=t["poly"],t["error"]
        bounds=list(enclosure(P,E,split))
        left=min(x for x,y in bounds)
        right=max(y for x,y in bounds)
        g,h=average(P,E)
        need(F(left,scale)<=g<=h<=F(right,scale),"mean outside range")
        low+=g
        high+=h
        pieces.extend(bounds)
        cells.append(dict(cell=i,left=F(i,64),right=F(i+1,64),center=P[0]/Z,
                          lower=decimal(F(left,scale)),upper=decimal(F(right,scale),True),
                          error=decimal(F(E,Z),True),positive=sum(x>0 for x,y in bounds),
                          negative=sum(y<0 for x,y in bounds),n=split,
                          mean_lo=decimal(g),mean_hi=decimal(h,True)))
    risks=integrate(pieces,scale,(low/64,high/64))
    metrics=[dict(metric=k,lower=decimal(F(x)),upper=decimal(F(y),True),parts=len(pieces))
             for k,(x,y) in risks.items()]
    return cells,metrics


def direct(q,traces):
    """Independent double precision flux reconstruction at all centers and endpoints."""
    fx=a.phase.fx
    seq=a.sequence_of(q)
    op,m,jets=fx.setup("jets","low",q["jets"])
    x,_=fx.reached(q,"jets","low")
    u=fx.control(q["action"],jets)
    states=np.repeat(x,2,axis=0)
    cost=.01*np.mean(q["action"]**2)
    report=[]
    for i in range(49,82):
        drive=fx.flow.forcing(fx.coefficients(seq[i]),64)
        f=np.tile(drive,(2,1,1))
        if i==49:
            f[1]+=u
        states=fx.solve(op,states,f,m)
        cost+=float(np.diff(.5*op.inner(states,states))[0])
        t=traces[0]["trace"][i+1]
        gap=abs(cost-t["poly"][0]/Z)
        need(gap<=t["error"]/Z,"prefix discrepancy")
        report.append(dict(cell=-1,theta=None,t=i+1,cost=cost,center=t["poly"][0]/Z,
                           error=gap,budget=t["error"]/Z))
    lo,hi=map(float,a.arc(seq))
    for first in range(0,129,12):
        ids=list(range(first,min(129,first+12)))
        n=len(ids)
        vals=np.full(n,cost)
        w=np.repeat(states[:,None],n,axis=1)
        for i in range(82,100):
            drive=np.tile(seq[i].astype(float),(n,1))
            if i<91:
                drive[:,0]=lo+(hi-lo)*np.array(ids)/128
            f=np.stack([fx.flow.forcing(d,64) for d in fx.coefficients(drive)])
            w=fx.solve(op,w.reshape(2*n,64,33),np.tile(f,(2,1,1)),m).reshape(2,n,64,33)
            vals+=np.diff(.5*op.inner(w,w),axis=0)[0]
            for y,k in zip(vals,ids):
                for b in sorted({k//2,(k-1)//2} & set(range(64))):
                    local=k-(2*b+1)
                    t=traces[b+1]["trace"][i+1-82]
                    c=sum(x*local**l for l,x in enumerate(t["poly"]))/Z
                    err=abs(y-c)
                    need(err<=t["error"]/Z,"independent flux discrepancy")
                    report.append(dict(cell=b,theta=local,t=i+1,cost=y,center=c,error=err,budget=t["error"]/Z))
        print("flux check",ids[-1]+1,"of 129",flush=True)
    need(len(report)==33+64*3*18,"missing scalar check")
    return report


def match(path,traces):
    """Compare separately rerun integer histories without accepting unexpected keys."""
    keys={"initial":-1,**{f"cell{j:02d}":j for j in range(64)}}
    paths=sorted(Path(path).glob("*.json"))
    need("initial.json" in [p.name for p in paths],"need the full incoming history")
    for p in paths:
        need(p.stem in keys,"unknown cell")
        data=json.loads(p.read_bytes())
        need(data==traces[1+keys[p.stem]],"changed trajectory "+p.stem)
    print("identical integer traces",len(paths))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--flux-check",action="store_true")
    p.add_argument("--compare",type=Path)
    args=p.parse_args()
    q,traces,items=study(args.root)
    cells,metrics=calculate(traces)
    rt.write_table(args.out/"angle_cells.csv",cells)
    rt.write_table(args.out/"angle_metrics.csv",metrics)
    rt.write_table(args.out/"angle_work.csv",items)
    for row in metrics:
        print(row["metric"],row["lower"],row["upper"],flush=True)
    if args.compare:
        match(args.compare,traces)
    if args.flux_check:
        table=direct(q,traces)
        rt.write_table(args.out/"angle_flux.csv",table)
        print("checked",len(table),max(x["error"] for x in table),flush=True)


if __name__=="__main__":
    main()
