"""Audit correction of the previous command on two noisy sensor layouts. NumPy only."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np


TASKS=("jets","turb")
SENSORS={"jets":36,"turb":16}
STAGES=("stress","refine","utility")
TAGS=("W","E")
STRESS=("g80","g101","g105","g120","low_out_high_return","high_out_low_return","lead","perp")
UTILITY=("base","g80","g90","constant14","onehalf","high_out_low_return")
FIELD=tuple(f"{a}_{b}_{s}" for a in "CF" for b in ("history","forcing_span") for s in (25,50))
LOAD=tuple(f"{a}_{s}" for a in "GL" for s in (50,100,150))
FIXED=("W_base","W_constant14","W_onehalf")
SUPERVISED=("E_base","E_constant14","E_onehalf","E_g90")
EVENTS=("crossed_feedback","leading_direction","boundary_gap","positive_w90",
        "beats_fixed_w","beats_supervised","beats_learned_load","beats_field")
FLAGS=("physical","latent","readout","nonfinite","excess","lock")
VALUE=("raw_cost","state_cost","action_cost")
COLUMNS=("env","stage","arm","other","metric","mean","low","high")


def check(ok,message):
    if not ok:
        raise ValueError(message)


def names(stage):
    cases=UTILITY if stage=="utility" else STRESS
    return ("zero",*(t+"_"+k for t in TAGS for k in cases),*((FIELD+LOAD) if stage=="utility" else ()))


def arrays(task,stage,values,clocks,n=256,b=32):
    labels=names(stage)
    check(values.shape==(b,len(labels),n,3) and clocks.shape==(b,len(labels),n,7),"Missing policy or start")
    check(np.issubdtype(clocks.dtype,np.signedinteger) and
          np.isin(clocks[...,:6],np.r_[-1,1:501]).all() and
          np.isin(clocks[...,-1],(0,1)).all(),"Bad event times")
    check(not np.isinf(values).any() and np.all(values[np.isfinite(values)]>=0),"Invalid charges")
    z=values[:,0,:,0].astype(float)
    check((values[:,0,:,2]==0).all(),"Untreated effort")
    result={}
    for j,label in enumerate(labels):
        raw,field,fee=values[:,j].astype(float).transpose(2,0,1)
        c=clocks[:,j]
        with np.errstate(invalid="ignore",divide="ignore",over="ignore"):
            g=np.where(np.isfinite(z)&(z>0),100.*(z-raw)/z,np.nan)
        ordinary=(~np.isfinite(g))|(~np.isfinite(field))|(~np.isfinite(fee))|(c[...,:4]>0).any(-1)|(c[...,6]!=0)
        growth,held=(c[...,i] for i in (4,5))
        check(np.all((held==-1)|(held>=4)) and (label[0] in TAGS or np.all(held==-1)),
              "Invalid four-command event")
        alerts=ordinary|(growth>0)
        before=(held>0)&(held<growth)
        clean=~alerts.any(-1)
        ordered=np.sort(g,axis=1)
        lower=np.maximum(0,np.minimum(10,n-10*np.arange(n)))
        summary=dict(gain=g.mean(1),cost=raw.mean(1),field=field.mean(1),effort=fee.mean(1),
                     worst10=np.where(np.isfinite(g).all(1),ordered[:,:(n+9)//10].mean(1),np.nan),
                     cvar10=np.where(np.isfinite(g).all(1),(ordered*lower).sum(1)/n,np.nan),
                     invalid=(~np.isfinite(g)).mean(1),adverse=((g<0)|~np.isfinite(g)).mean(1),
                     physical=(c[...,0]>0).mean(1),internal=(c[...,1]>0).mean(1),
                     readout=(c[...,2]>0).mean(1),numerical=(c[...,3]>0).mean(1),
                     ordinary=ordinary.mean(1),excess=(growth>0).mean(1),any_event=alerts.mean(1),
                     held=(held>0).mean(1),held_before_excess=before.mean(1))
        result[label]=dict(summary=summary,clean=clean,improved=clean&(summary["gain"]>0),
                           gain=g,raw=raw,n=n,excess=(growth>0).sum(1),before=before.sum(1),
                           alerts=alerts.sum(1))
    return result


def events(rows):
    """Use counts for the conjunctions, distinguishing held-before from simultaneous."""
    control=rows["utility"]["zero"]
    flags={key:np.ones_like(control["clean"]) for key in EVENTS}
    for s in STAGES[:2]:
        a=rows[s]
        n=a["zero"]["n"]
        for k in EVENTS[:3]:
            flags[k]&=a["zero"]["clean"]
        for tag in TAGS:
            x={k:a[tag+"_"+k] for k in STRESS}
            for k in ("g80","high_out_low_return"):
                flags[EVENTS[0]]&=x[k]["improved"]
            for k in ("g120","low_out_high_return"):
                flags[EVENTS[0]]&=2*x[k]["excess"]>n
            flags[EVENTS[1]]&=x["lead"]["improved"]&(2*x["perp"]["excess"]>n)
            flags[EVENTS[2]]&=(20*x["g101"]["alerts"]<n)&(2*x["g120"]["before"]>n)
    u=rows["utility"]
    a=u["W_g90"]
    flags[EVENTS[3]]&=a["improved"]&control["clean"]
    for k,peers in zip(EVENTS[4:],(FIXED,SUPERVISED,LOAD,FIELD),strict=True):
        flags[k]&=flags[EVENTS[3]]
        for p in peers:
            flags[k]&=u[p]["clean"]&((a["gain"]-u[p]["gain"]).mean(1)>0)
    return flags


def exact(wins):
    check(0<=wins<=32,"Invalid block count")
    numerator=sum(math.comb(32,j) for j in range(wins,33))
    p=numerator/2**32
    return (p,min(1.,p*16),int(numerator*320<=2**32))


def weights():
    idx=np.random.Generator(np.random.PCG64(20261217)).integers(32,size=(20000,32))
    return np.stack([(idx==i).sum(1) for i in range(32)],axis=1)/32.


def estimate(x,w):
    if not np.isfinite(x).all():
        return (None,)*3
    sample=(x[None,:]*w).sum(-1)
    return float(x.mean()),*map(float,np.quantile(sample,[.025,.975]))


def compare(stage):
    if stage=="utility":
        return (("W_g90",name) for name in names(stage) if name!="W_g90")
    return ((p+"_"+x,p+"_"+y) for p in TAGS for x,y in
            (("lead","perp"),("high_out_low_return","g120"),("g80","low_out_high_return"),
             ("g120","g101")))


def descriptive(task,stage,rows,w):
    table={}
    for label,a in rows.items():
        for k,x in a["summary"].items():
            table[task,stage,label,"",k]=estimate(x,w)
    for l,r in compare(stage):
        left,right=rows[l],rows[r]
        values=dict(gain=(left["gain"]-right["gain"]).mean(1),saving=(right["raw"]-left["raw"]).mean(1))
        for m in ("excess","any_event","adverse","cvar10"):
            values[m]=left["summary"][m]-right["summary"][m]
        for k,x in values.items():
            table[task,stage,l,r,k]=estimate(x,w)
    return table


def modes(R,P,W):
    """Six sensor-major lags. Work with rows, oldest action first."""
    m=R.shape[1]
    R,P,W=R.astype(float),P.astype(float),W.astype(np.float32)
    check(R.shape==(8,m) and W.shape==(m*6,8) and P.shape==(8,8) and
          np.allclose(P,P.T,atol=1.e-6) and np.allclose(P@P,P,atol=1.e-6) and
          abs(np.trace(P)-2.)<1.e-6,"Bad response or actuator plane")
    nominal=R@W.astype(float).reshape(m,6,8).sum(1)@P
    eig,vec=np.linalg.eig(nominal.T)
    j=np.argmax(eig.real)
    check(eig[j].real>0 and abs(eig[j].imag)<1.e-8 and
          eig[j].real-np.max(np.delete(eig.real,j))>1.e-5,"Ambiguous gain threshold")
    g=1./eig[j].real
    direction=vec[:,j].real
    direction/=np.linalg.norm(direction)
    check(np.linalg.norm(P@direction-direction)<1.e-6,"Leading direction off plane")
    plane=P-np.outer(direction,direction)
    normal=np.linalg.eigh(plane)[1][:,-1]
    normal-=direction*(normal@direction)
    normal/=np.linalg.norm(normal)

    def change(which):
        if which in ("lead","perp"):
            v=direction if which=="lead" else normal
            return np.eye(8)-np.outer(v,v)/3.,g*1.2
        if which=="low_out_high_return":
            return 1.5*np.eye(8),g*.8
        if which=="high_out_low_return":
            return (2./3.)*np.eye(8),g*1.2
        fixed={"base":1.,"onehalf":1.5,"constant14":1.4}
        return np.eye(8),fixed[which] if which in fixed else g*float(which[1:])/100.

    out={}
    for case in dict.fromkeys((*STRESS,*UTILITY)):
        D,scale=change(case)
        a=(D@R).astype("<f4").astype(float)
        w=(W*np.float32(scale)).astype(float)
        last=np.array([a@w[j::6]@P for j in range(6)])
        history=np.zeros((48,48))
        history[8:,:-8]=np.eye(40)
        history[:,-8:]=last.reshape(48,8)
        dc=last.sum(0)
        det=np.linalg.det(np.eye(8)-dc)
        check(abs(np.linalg.det(np.eye(48)-history)-det)<2.e-10,
              "History and zero-frequency determinants disagree")
        out[case]=(g,abs(np.linalg.eigvals(history)).max(),det,np.linalg.eigvals(dc).real.max())
    return out


def process(arrays_in,pilot=False):
    n,b=(16,1) if pilot else (256,32)
    w=weights() if not pilot else np.ones((1,1))
    tables,diagnostics,ballots={},{},{}
    expected=set()
    for task in TASKS:
        records={}
        for stage in STAGES:
            key=task+"_"+stage
            cv,ev=key+"_charges",key+"_events"
            expected.update((cv,ev))
            data=arrays(task,stage,arrays_in[cv],arrays_in[ev],n,b)
            records[stage]=data
            tables.update(descriptive(task,stage,data,w))
        if not pilot:
            for event,x in events(records).items():
                ballots[task,event]=x.astype(int)
        fields=[task+"_"+k for k in ("response","projector","coefficients")]
        expected.update(fields)
        R,P,coef=[arrays_in[k] for k in fields]
        m=SENSORS[task]
        check(R.shape==(8,m) and coef.shape==(b,2,6*m,8),"Incorrect number of sensor taps")
        for j in range(b):
            for l,method in enumerate(TAGS):
                results=modes(R,P,coef[j,l])
                for s in STAGES:
                    for case in (UTILITY if s=="utility" else STRESS):
                        diagnostics[task,s,str(j),method+"_"+case]=results[case]
    check(set(arrays_in)==expected,"Unexpected panel")
    return tables,diagnostics,ballots


def compare_csv(path,values,header,key_length,rel=2.e-8,abs_tol=1.e-10):
    keys=set()
    with path.open(encoding="ascii",newline="") as f:
        lines=csv.reader(f)
        check(tuple(next(lines))==header,"Changed header in "+path.name)
        for line in lines:
            key=tuple(line[:key_length])
            check(len(line)==len(header) and key not in keys and key in values,"Unexpected result")
            keys.add(key)
            for x,y in zip(values[key],line[key_length:],strict=True):
                if not ((x is None and not y) or
                        (x is not None and y and math.isclose(x,float(y),rel_tol=rel,abs_tol=abs_tol))):
                    raise ValueError(f"{key} gave {x}, expected {y}")
    check(keys==set(values),"Missing results in "+path.name)


MODES=("env","stage","block","arm","threshold","radius","determinant","maximum_real")
VOTES=("env","event",*(str(j) for j in range(32)))
PVALUES=("env","event","wins","p","adjusted","reject")


def write(path,header,values):
    with path.open("x",encoding="ascii",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(header)
        for key in sorted(values):
            writer.writerow((*key,*values[key]))


def main(root,out):
    inventory=json.loads((root/"inventory.json").read_bytes())["sha256"]
    for name in ("feedback.npz","costs.csv","poles.csv","signs.csv","tests.csv"):
        check(inventory[name]==hashlib.sha256((root/name).read_bytes()).hexdigest(),"Changed "+name)
    with np.load(root/"feedback.npz",allow_pickle=False) as packet:
        check(len(set(packet.files))==len(packet.files),"Repeated data")
        tables,poles,blocks=process(packet)
    tests={k:(int(x.sum()),*exact(int(x.sum()))) for k,x in blocks.items()}
    for name,vals,cols,n in (("costs",tables,COLUMNS,5),("poles",poles,MODES,4),
                             ("signs",blocks,VOTES,2),("tests",tests,PVALUES,2)):
        compare_csv(root/(name+".csv"),vals,cols,n,*((0.,0.) if name in ("signs","tests") else ()))
    if out:
        out.mkdir(exist_ok=False,parents=True)
        for name,vals,cols in (("costs",tables,COLUMNS),("poles",poles,MODES),("signs",blocks,VOTES),("tests",tests,PVALUES)):
            write(out/(name+".csv"),cols,vals)
    print(len(tables),"statistics,",len(poles),"linearizations,",len(blocks)*32,"events")
    for t in TASKS:
        for k in EVENTS:
            wins,p,adj,passed=tests[t,k]
            print(t,k,wins,"/ 32",f"adjusted p={adj:.5g}","passes" if passed else "inconclusive")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    main(Path(__file__).resolve().parent,parser.parse_args().out)
