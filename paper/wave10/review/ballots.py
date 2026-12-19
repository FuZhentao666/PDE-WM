"""Derive five families of decisions from ordered start-level costs and diagnostics."""
from __future__ import annotations

import argparse
import csv
from io import BytesIO
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

KEY=("family","environment","event_or_left","right")
B,N=32,256
FLOWS=("jets","turb")
TASKS=("ks",*FLOWS)
EXTERNAL=("cg_burgers","cg_ac","cg_ks")
NAMES=("zero","state","direct","fir","contrast")
RANDOM=("random_span","random2","random3","random4","random5")
EXTRA=(*RANDOM,"projected","norm","direct_projected","fir_projected","task_half","direct_half",
       "task_load","default_load","task_recurrent","cos_load","sin_load")
CUTS=(0,10,20,50,100,200,250,500)
CG_PAIRS={"half.direct":("zero","half.adaptive_linear","half.contrast","half.fir"),
          "half.contrast":("half.fir","half.state"),"ph":("linear","ph.fixed","free")}
CG=tuple(sorted(set(CG_PAIRS).union(*CG_PAIRS.values())))
MODELS=("linear","free","ph","gru")
READERS=("contrast","state")
PARITY=("orientation","fixed_response","period_and_sign","reverse","phase_boundary","lag_boundary","lag_quarter")
CALIBRATION={"nominal_zero":("nominal","zero"),"nominal_supervised":("nominal","supervised"),
             "nominal_matched_supervised":("nominal","match_supervised"),
             "matched_nominal_supervised":("match_nominal","supervised"),
             "nominal_larger_supervised":("nominal","threehalf_supervised"),
             "nominal_diagonal":("nominal","diagonal"),"nominal_isotropic":("nominal","isotropic"),
             "nominal_unadjusted":("nominal","unadjusted"),
             "equal_effort":("yoke_nominal","yoke_supervised")}
SIZES={"replication":53,"phase":32,"cg_blocks":54,"ks_blocks":32,"signed_replay":4}
SEEDS={"replication":(511013,137),"phase":(7100399,971),"cg_blocks":(416701,257),
       "ks_blocks":(871211,151),"signed_replay":(103271003,317)}


def need(flag,text):
    if not flag:
        raise ValueError(text)


def parity(j):
    need(j in (0,4),"Unknown location")
    g=f"g{j}"
    return {PARITY[0]:((g,"zero"),(g,f"g{4-j}")),
            PARITY[1]:((g,"zero"),(g,"fixed_cross")),
            PARITY[2]:(("zero",f"g{j+8}"),("corrected_pi","zero"),("corrected_pi",f"g{j+8}"),
                       (f"g{j+16}","zero")),
            PARITY[3]:((g,"zero"),("zero","reverse")),
            PARITY[4]:((f"g{j+2}","zero"),("zero",f"g{j+3}")),
            PARITY[5]:(("lag2","zero"),("zero","lag3")),
            PARITY[6]:(("lag0","zero"),("zero","lag4"))}


def variants():
    yield "zero"
    yield "fir"
    for model in MODELS:
        for loss in READERS:
            for role in ("whole","carry","zero","oracle"):
                yield (model,loss,role,-4,-4)
            for role in ("whole","carry"):
                yield (model,loss,role,-3,-3)
            if model=="linear":
                yield (model,loss,"carry",-3,-4)
    for x,y in ((-4,-4),(1,-4),(1,1)):
        yield ("linear","kf","adaptive",x,y)


def key(v):
    return "history_"+(v if isinstance(v,str) else "_".join(map(str,v)))


def panels():
    for env in FLOWS:
        for j in (0,4,None):
            pairs=CALIBRATION.values() if j is None else (
                x for group in parity(j).values() for x in group)
            for arm in sorted({k for p in pairs for k in p}|{"zero"}):
                yield (env,j,arm),f"phase_{env}_{'cal' if j is None else j}_{arm}"


def schema():
    for env in FLOWS:
        for arm in EXTRA:
            yield f"rep_{env}_{arm}",2
    for _,name in panels():
        yield name,2
    for e in EXTERNAL:
        for arm in CG:
            yield f"control_{e}_{arm}",3
    for v in variants():
        # Costs and alarms for every method. Error terms only where the rule requires them.
        n=2
        if type(v) is tuple:
            if v[2] in ("whole","carry","zero") and v[3:]==(-4,-4):
                n+=2
            if v[0]=="linear" and v[2]=="whole":
                n+=1
        yield key(v),n


def validate(a):
    sizes=dict(schema())
    need(set(sizes)==set(a) and len(sizes)==len(list(schema())),"Missing or repeated arm")
    for name,n in sizes.items():
        x=a[name]
        need(x.shape==(B,N,n) and x.dtype.str=="<f8" and not np.isinf(x).any(),"Wrong data "+name)
        need(np.all(np.isnan(x)|(x>=0)) and np.isin(x[...,1],[0.,1.]).all(),"Bad cost or flag "+name)
        if name.startswith("control_"):
            need(np.isin(x[...,2],[0.,1.]).all(),"Bad extra alarm flag")
        need(np.all(np.isfinite(x[...,0])|(x[...,1]==1)),"Unmarked invalid endpoint")


def scores(x,z):
    with np.errstate(divide="ignore",invalid="ignore",over="ignore"):
        g=np.where((z>0)&np.isfinite(z),100*((z-x[...,0])/z),np.nan)
    return g,(x[...,1]>0)|~np.isfinite(g)


def mean(values):
    a=np.asarray(values,dtype=float)
    need(a.shape==(B,N),"Wrong aggregation axes")
    return np.array([math.fsum(row)/N if np.isfinite(row).all() else np.nan for row in a])


def record(table,k,failed,*requirements):
    need(k not in table and failed.shape==(B,N) and failed.dtype==np.bool_,"Invalid block inputs")
    need(requirements and all(r.shape==(B,) and r.dtype==np.bool_ for r in requirements),"Bad criteria")
    count=failed.sum(1)
    table[k]=(np.logical_and.reduce(requirements)&(count==0),count)


def win(table,k,arms,a,b,zero):
    g,bad=arms[a]
    q,other=arms[b]
    diff=g-q
    record(table,k,bad|other|zero|~np.isfinite(diff),mean(diff)>0)


def replication(table,data,p,paths):
    for env in TASKS:
        raw={}
        for k in NAMES:
            a=p[f"block_{env}_{k}"][:,0]
            raw[k]=np.stack([a[...,0],(a[...,1:]>0).any(2)],axis=-1)
        if env in FLOWS:
            raw.update({k:data[f"rep_{env}_{k}"] for k in EXTRA})
        z=raw["zero"][...,0]
        arms={k:scores(row,z) for k,row in raw.items()}
        invalid=arms["zero"][1]
        if env in FLOWS:
            arms["random_mean"]=(sum(arms[k][0] for k in RANDOM)/5,
                                 np.logical_or.reduce([arms[k][1] for k in RANDOM]))
        compare={"contrast":NAMES[:4]}
        if env in FLOWS:
            compare.update(projected=("zero","contrast","norm","random_mean","direct_projected","fir_projected"),
                           task_half=("zero","direct_half"),
                           task_load=("zero","default_load","task_half","task_recurrent"),
                           cos_load=("zero","sin_load","default_load","task_load"))
        for i,peers in compare.items():
            for j in peers:
                win(table,("replication",env,i,j),arms,i,j,invalid)
        cuts={s:paths[f"cut_{env}_{s}"] for s in CUTS}
        need(np.array_equal(z,cuts[0][...,1],equal_nan=True) and
             np.array_equal(raw["contrast"][...,0],cuts[500][...,1],equal_nan=True),"Unpaired withdrawal")
        local=sum(x[...,3] for x in cuts.values())
        g,flag=arms["contrast"]
        record(table,("replication",env,"reversal","majority"),invalid|flag|~np.isfinite(local),
               ((g<0)&(local>0)).sum(1)>N//2)
        def after(s):
            x=cuts[s]
            return scores(np.stack([x[...,1],(x[...,2]<=500)|(cuts[500][...,2]<=s)],axis=-1),z)
        partial,b1=after(50)
        extended,b2=after(250)
        with np.errstate(divide="ignore",invalid="ignore"):
            early=100*(cuts[0][...,0]-cuts[50][...,0])/cuts[0][...,0]
            local2=100*sum(cuts[s][...,3] for s in (100,200,250))/z
            delta=extended-partial
        record(table,("replication",env,"withdrawal","early"),invalid|b1|~np.isfinite(early),
               mean(early)>0,mean(partial)<0)
        record(table,("replication",env,"withdrawal","middle"),
               invalid|b1|b2|~np.isfinite(local2)|~np.isfinite(delta),mean(local2)>0,mean(delta)<0)


def phase(table,data):
    by_task={}
    for (env,j,arm),k in panels():
        by_task.setdefault((env,j),{})[arm]=data[k]
    for env in FLOWS:
        for names,indices in ((PARITY,(0,4)),(CALIBRATION,(None,))):
            for name in names:
                fail=np.zeros((B,N),bool)
                positive=[]
                for j in indices:
                    raw=by_task[env,j]
                    z=raw["zero"][...,0]
                    if j==4:
                        need(np.array_equal(z,by_task[env,0]["zero"][...,0],equal_nan=True),"Changed phase zero")
                    fail|=scores(raw["zero"],z)[1]
                    pairs=(CALIBRATION[name],) if j is None else parity(j)[name]
                    for i,k in pairs:
                        a,f=scores(raw[i],z)
                        b,g=scores(raw[k],z)
                        fail|=f|g
                        positive.append(mean(a-b)>0)
                record(table,("phase",env,name,""),fail,*positive)


def external(table,data,expanded=False):
    for e in EXTERNAL:
        raw={arm:data[f"control_{e}_{arm}"] for arm in CG}
        z=raw["zero"][...,0]
        arms={k:scores(row,z) for k,row in raw.items()}
        if expanded:
            arms={k:(values,bad|(raw[k][...,2]>0)) for k,(values,bad) in arms.items()}
        for i,candidates in CG_PAIRS.items():
            for j in candidates:
                for left,right in ((i,j),(j,i)):
                    win(table,("cg_blocks",e,left,right),arms,left,right,arms["zero"][1])


def histories(table,data):
    raw={arm:data[key(arm)] for arm in variants()}
    z=raw["zero"][...,0]
    arms={a:scores(row,z) for a,row in raw.items()}
    def delta(x,y):
        return mean(arms[x][0]-arms[y][0])
    def emit(tag,model,loss,role,used,*values):
        failed=np.logical_or.reduce([arms[a][1] for a in ("zero",*used)])
        name="/".join((tag,model,loss,role))
        record(table,("ks_blocks","ks",name,""),failed,*(np.isfinite(v)&(v>0) for v in values))
    for loss in READERS:
        for model in MODELS:
            def code(q):
                return model,loss,q,-4,-4
            full,carry=code("whole"),code("carry")
            for other in (carry,code("zero")):
                emit("reversal",model,loss,other[2],(full,other),delta(other,full),
                     *(mean(raw[other][...,j])-mean(raw[full][...,j]) for j in (2,3)))
            w2=(model,loss,"whole",-3,-3)
            c2=(model,loss,"carry",-3,-3)
            gap=delta(carry,full)
            emit("refit",model,loss,"joint",(carry,full,c2,w2),gap,gap-abs(delta(c2,w2)),delta(w2,full))
            if model=="linear":
                a=(model,loss,"carry",-3,-4)
                emit("planning",model,loss,"only",(carry,full,a,w2),gap,gap-abs(delta(a,w2)),
                     mean(raw[full][...,-1])-mean(raw[w2][...,-1]))
        for arm in ("carry","oracle"):
            models=[(k,loss,arm,-4,-4) for k in MODELS]
            emit("fir","all",loss,arm,["fir",*models],*(delta("fir",k) for k in models))
    old=("linear","kf","adaptive",-4,-4)
    for k,kind in ((-4,"only"),(1,"joint")):
        new=("linear","kf","adaptive",1,k)
        emit("recursive","linear","kf",kind,(new,old),delta(new,"zero"),delta(new,old))


def signed(table,paths):
    # Exact comparison of the unrounded binary H500 endpoints.
    left=100*(2**24-502)
    right=99*(2**24-3*502)
    def ok(x,y):
        a,b=float(x).as_integer_ratio()
        c,d=float(y).as_integer_ratio()
        return left*a*d<right*c*b
    for env in FLOWS:
        for source in ("own","swap"):
            qualify=np.ones((B,N),bool)
            failed=np.zeros((B,N),bool)
            for step in (2,4):
                z,p,n=(paths[f"sign_{env}_{step}_{s}"] for s in ("zero",source+"_plus",source+"_minus"))
                for x in (z,p,n):
                    failed|=(x[...,5:]>0).any(2)
                worst=np.maximum(p[...,4],n[...,4])
                zero=z[...,4]
                need(np.isfinite([worst,zero]).all() and (worst>=0).all() and (zero>0).all(),"Missing signed costs")
                qualify&=np.fromiter((ok(x,y) for x,y in zip(worst.flat,zero.flat)),bool,count=B*N).reshape(B,N)
            record(table,("signed_replay",env,source,""),failed,qualify.sum(1)>=13)


def recount(data,p,paths):
    validate(data)
    out={}
    replication(out,data,p,paths)
    phase(out,data)
    external(out,data)
    histories(out,data)
    signed(out,paths)
    need(len(out)==sum(SIZES.values()) and all(sum(k[0]==s for k in out)==v for s,v in SIZES.items()),
         "Incomplete family")
    return out


def crosscheck(table,reference,expanded):
    with reference.open(encoding="ascii",newline="") as f:
        seen=set()
        for r in csv.DictReader(f):
            k=tuple(r[x] for x in KEY)
            start,step=SEEDS[k[0]]
            i,left=divmod(int(r["dataset"])-start,step)
            need(k in table and not left and 0<=i<B and (k,i) not in seen,"Repeated or unknown assignment")
            seen.add((k,i))
            vote,missing=table[k]
            need((int(vote[i]),int(missing[i]))==(int(r["win"]),int(r["failed"])),
                 f"Mismatch at {k}, block {i} with {vote[i]} and {missing[i]} failures")
            extra=(r["expanded_win"],r["expanded_alarms"])
            if k[0]=="cg_blocks":
                v,n=expanded[k]
                need(extra==(str(int(v[i])),str(n[i])) and v[i]<=vote[i] and n[i]>=missing[i],
                     f"Incorrect extra alarm sensitivity at {k}, block {i}")
            else:
                need(extra==("",""),"Unexpected sensitivity label")
        need(len(seen)==B*len(table),"Missing block")


def dump(table,path):
    with path.open("x",newline="",encoding="ascii") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow((*KEY,*(f"block_{i}" for i in range(B))))
        for k,(v,_) in sorted(table.items()):
            w.writerow((*k,*map(int,v)))


def read(root,name,path):
    with ZipFile(root/(name+"-audit.zip")) as z:
        raw=z.read(path+".npz")
    return np.load(BytesIO(raw),allow_pickle=False)


def main(root,out):
    with np.load(root/"ballot-inputs.npz",allow_pickle=False) as extra, read(root,"primary","outcomes") as p, \
            read(root,"paths","paths") as paths:
        need(len(set(extra.files))==len(extra.files),"Repeated data member")
        data={k:extra[k] for k in extra.files}
        table=recount(data,p,paths)
        expanded={}
        external(expanded,data,True)
    crosscheck(table,root/"assigned.csv",expanded)
    print("Additional external wins lost with latent alarms",
          sum(int((table[k][0]&~v[0]).sum()) for k,v in expanded.items()))
    if out:
        dump(table,out)
    for family,tests in SIZES.items():
        v=[t for k,t in table.items() if k[0]==family]
        print(family,tests*B,"votes",sum(int(a.sum()) for a,_ in v),"wins",
              sum(int(b.sum()) for _,b in v),"failed start entries across comparisons")
    print("Recalculated",len(table)*B,"decisions from ordered starts")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    main(Path(__file__).resolve().parent,p.parse_args().out)
