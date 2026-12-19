"""Check the free-distance identity, event ordering and matched blocks without a simulator."""
from __future__ import annotations

import argparse
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

TASKS=("jets","turb")
SCHEMES=("low","wide","fine")
RULES=tuple(k+"_"+r for k in ("contrast","oracle") for r in ("local","half","full","continuation"))
PARTS=("separation","alignment","saving","net","transport","viscous","defect","injection",
       "pulse","effort","distance","terminal","sum_abs_defect")
EXTRA=("reference","charge","cost_error","distance_error","alignment_error","max_increment","max_defect")
DATES=("first_growth","first_guard","first_stage","first_loss")
ALARMS=("numerical","physical","latent")
FLAGS=(*ALARMS,"lost","unavailable")
PERIODS=("periods_growing","periods_guarded")
SERIES=("zero","free","paid_field","pulse","before","after","alignment","transport","viscous","effort")
HEADER=("env","scheme","arm","metric","missing_blocks","mean","ci_low","ci_high")


def need(test,message):
    if not test:
        raise ValueError(message)


def close(a,b,name):
    need(np.allclose(a,b,rtol=2.e-10,atol=3.e-10,equal_nan=True),"Incorrect "+name)


def read(file):
    with np.load(file,allow_pickle=False) as source:
        vals={k:source[k] for k in source.files}
        need(len(vals)==len(source.files),"Duplicate field")
    data={}
    for keys,dtype in ((FLAGS,np.bool_),(DATES+PERIODS,np.int16),(PARTS+EXTRA,np.float64)):
        for k in keys:
            a=vals.pop(k)
            need(a.shape==(192,8,16) and a.dtype==dtype,"Unexpected dimensions for "+k)
            data[k]=a.reshape(3,32,2,8,16)
    trace={}
    for k in SERIES:
        a=vals.pop("example_"+k)
        n=1 if k=="zero" else 8
        need(a.shape==((6,1,500) if n==1 else (6,n,1,500)) and a.dtype==np.float64,
             "Bad example "+k)
        trace[k]=a.reshape(3,2,n,500)
    need(not vals,"Unexpected measurements")
    return data,trace


def matched(data,packet):
    """Pair with a different copy of the paid and untreated charges, fees, pulses and alarms."""
    with ZipFile(packet) as z:
        content=z.read("starts.npz")
    with np.load(BytesIO(content),allow_pickle=False) as obs:
        for task,e in enumerate(TASKS):
            prefix="margin_"+e+"_"
            def end(rule):
                p=obs[prefix+rule+"_path"]
                need(p.shape[:4]==(32,3,5,16),"Unmatched intervention paths")
                return p[:,:,4].transpose(1,0,2,3)
            def alarms(rule):
                t=obs[prefix+rule+"_time"]
                need(t.shape[:3]==(32,3,16),"Unmatched intervention alarms")
                return t.transpose(1,0,2,3)[...,:3]>0
            z=end("zero")[...,0]
            a=alarms("zero")
            for arm,r in enumerate(RULES):
                p=end(r)
                mask=a|alarms(r)
                d={k:v[:,:,task,arm] for k,v in data.items()}
                for j,k in enumerate(ALARMS):
                    need(np.array_equal(mask[...,j],d[k]),"Wrong parent alarm "+k)
                ok=~d["unavailable"]
                need(np.isfinite(p[...,0][ok]).all() and (z[ok]>0).all(),"Invalid intervention cost")
                for k,y in (("charge",p[...,0]),("effort",p[...,1]),("saving",p[...,2]),
                            ("pulse",p[...,3]-p[...,1]),("reference",z)):
                    close(d[k][ok],y[ok],"linked "+k)
    return data["unavailable"].size


def examples(data,trace):
    """The first block and start were fixed for each scheme and task."""
    d={k:v[:,0,:,:,0] for k,v in data.items()}
    z,y,x,u,b,a,c,t,v,e=(trace[k] for k in SERIES)
    bad=~np.isfinite(np.stack(np.broadcast_arrays(*trace.values()))).all(axis=(0,-1))
    with np.errstate(invalid="ignore",over="ignore"):
        prev=np.roll(a,1,axis=-1)
        prev[...,0]=0.
        inc=b-prev
        resid=inc-(t+v)
        # Use the original grouping for the guard and the order of the cumulative sums.
        guard=inc>np.abs(inc-t-v)+1.e-9*np.maximum.reduce([np.ones_like(b),b,prev,
                                                          np.broadcast_to(z,b.shape),y])
        paid=x+e
        loss=paid.cumsum(-1)>z.cumsum(-1)
        bad=bad|d["numerical"]|~np.isfinite(inc-t-v).all(-1)|(z.cumsum(-1)[...,-1]<=0)
        bad=bad|~np.isfinite(paid.cumsum(-1)-z.cumsum(-1)).all(-1)
        need(np.array_equal(bad,d["unavailable"]),"Missing example observations")
        good=~bad
        for k,q in zip(DATES,(inc>0,guard,paid>z,loss),strict=True):
            when=np.where(q.any(-1),1+np.argmax(q,axis=-1),-1)
            need(np.array_equal(d[k][good],when[good]),"Incorrect date "+k)
        for k,mask in zip(PERIODS,(inc>0,guard),strict=True):
            need(np.array_equal(d[k][good],mask.sum(-1)[good]),"Wrong duration")
        close((y-c)[good],(z+b)[good],"free energy from the cross term")
        total=lambda series: series.sum(-1)
        # Sum the running prefix sums, independently of the horizon weights.
        prefix=lambda series: series.cumsum(-1).sum(-1)
        series=dict(separation=total(b),alignment=total(c),saving=total(y-paid),net=total(paid-z),
                    transport=prefix(t),viscous=prefix(v),defect=prefix(resid),
                    injection=prefix((a-b)[...,:-1]),pulse=total(u),effort=total(e),
                    distance=total(a),terminal=a[...,-1],sum_abs_defect=total(abs(resid)),
                    charge=total(paid),reference=np.broadcast_to(total(z),good.shape),
                    max_increment=inc.max(-1),max_defect=abs(resid).max(-1))
        for k,q in series.items():
            close(q[good],d[k][good],"example "+k)
    return good.size


def measures(d,full):
    """One vector of quantities for each start of every block in a single arm."""
    ok=~d["unavailable"]
    for k in PARTS+EXTRA:
        need(np.array_equal(np.isfinite(d[k]),ok) and np.isnan(d[k][~ok]).all(),"Changed mask "+k)
    for k in DATES+PERIODS:
        start=-1 if k in DATES else 0
        t=d[k]
        need((t[~ok]==-2).all() and ((t[ok]>=start)&(t[ok]<=500)).all() and
             (k not in DATES or (t[ok]!=0).all()),"Out of range "+k)
    g,r,s,l=(d[k] for k in DATES)
    need(np.all(((r<0)|((g>0)&(g<=r))) & ((s>0)|(l<0)) &
                ((g>0)==(d["periods_growing"]>0)) & ((r>0)==(d["periods_guarded"]>0)) &
                (d["periods_guarded"]<=d["periods_growing"])),"Inconsistent first events")
    b,a,u,e,y,z=(d[k] for k in ("separation","distance","pulse","effort","charge","reference"))
    need(np.all((z[ok]>0)&(d["viscous"][ok]<=0)&(a[ok]>=0)&(b[ok]>=0)&(u[ok]>=0)&(e[ok]>=0))
         and not (ok&d["numerical"]).any(),"Inconsistent distances, reference or alarm")
    need(np.array_equal(d["lost"],y>z) and np.all(~d["lost"]|(l>0)),"Wrong loss sign")
    close(d["net"],y-z,"cost difference")
    close(b+d["alignment"],d["net"]+d["saving"],"cost telescope")
    parts=[d[k] for k in ("transport","viscous","defect","injection")]
    need(np.all((abs(sum(parts)-b)<=2.e-11*np.maximum(1,b+sum(map(abs,parts))))[ok]),
         "Incorrect distance telescope")
    # Cauchy on the concatenated fields. The free separation is measured after a zero command.
    need(np.all((abs(d["alignment"])<=2*np.sqrt(b*z)+1.e-10*np.maximum(1,b+z))[ok]),
         "Cross term exceeds the norm bound")
    need(np.all((abs(np.sqrt(a)-np.sqrt(b))<=np.sqrt(u)+1.e-9*np.maximum(1,np.sqrt(a+b)))[ok]),
         "Incompatible paid and free distances")
    if full:
        need(np.all((d["saving"]+1.e-10*np.maximum(1,u+e)>=u+e)[ok]),"Missing full margin")
    usable=ok&full&((b==0)|((b<a)&(u>0)))
    upper=np.full_like(z,np.nan)
    upper[usable]=1.
    q=usable&(b>0)
    upper[q]+=b[q]*a[q]*u[q]/((a[q]-b[q])*(a[q]*u[q]+(a[q]+b[q])*e[q]))
    need(np.isfinite(upper[usable]).all() and
         np.all((y<=z*(upper+1.e-10)+1.e-11)[usable]),"Aggregate bound failed")
    out={k:d[k] for k in FLAGS+PARTS+("reference","charge")}
    out.update({k+"_pct":100*d[k]/z for k in PARTS})
    out.update({k:np.where(ok,d[k]/500.,np.nan) for k in PERIODS})
    out.update(alarm=d["numerical"]|d["physical"]|d["latent"],growth=g>0,guard=r>0,
               ever_stage=s>0,ever_loss=l>0,lost_no_guard=d["lost"]&(r<0),
               lost_before_guard=d["lost"]&(r>0)&(l<r),lost_no_growth=d["lost"]&(g<0),
               aggregate_contracts=a>b,coincident=(a==0)&(b==0),
               applicable=usable,useful=usable&(upper<=2))
    for kind,when in (("stage",s),("loss",l)):
        pair=(when>0)&(r>0)
        parts=dict(earlier=pair&(when<r),same=pair&(when==r),later=pair&(when>r),
                   alone=(when>0)&(r==-1),guard_only=(r>0)&(when==-1),neither=(r==-1)&(when==-1))
        need(np.array_equal(np.stack(list(parts.values())).sum(0),ok),"Event partition failed")
        out.update({kind+"_"+k:v for k,v in parts.items()})
    return out


def intersection(d,full):
    """Compare order labels at each original start, using all schemes at once."""
    good = np.logical_not(d["unavailable"]).all(axis=0)
    g = d["first_guard"]
    f = d["lost"]
    r = d["first_growth"]
    F = good & f.all(0)
    D, B, U, E = (d[k] for k in ("distance","separation","pulse","effort"))
    active = full & ((B == 0) | ((D>B) & (U>0)))
    with np.errstate(invalid="ignore"):
        easy = (B == 0) | (D*B*U <= (D-B)*(D*U+(D+B)*E))
    flags = dict(unavailable=~good, lost=F, guard=good & (g>0).all(0),
                 guard_no_loss=good & ((g>0) & ~f).all(0),
                 lost_no_guard=F & (g==-1).all(0), lost_no_growth=F & (r==-1).all(0),
                 aggregate_contracts=good & (D>B).all(0),
                 applicable=good & active.all(0), useful=good & (active & easy).all(0))
    for kind in ("stage","loss"):
        when = d["first_"+kind]
        # Labels 0 through 2 compare observed events. Labels 3 through 5 preserve censoring.
        order = np.where(when<0, np.where(g>0,4,5),
                         np.where(g<0,3,1+np.sign(when-g)))
        same = np.equal(order,order[:1]).all(0)
        prefix = kind+"_"
        for j,suffix in enumerate(("earlier","same","later","alone","guard_only","neither")):
            flags[prefix+suffix] = good & same & (order[0]==j)
        flags[prefix+"mixed"] = good & ~same
        earlier = good & ((order==0)|(order==3)).all(0)
        flags[prefix+"prior_or_alone"] = earlier
        # At every final loss there must be a first excess of each type.
        need(np.all((when>0)|~f), "Final loss without first excess")
        reduced = np.where(order==3,0,order)
        for j,suffix in enumerate(("prior_or_alone","same","later")):
            flags[prefix+"final_"+suffix] = F & (reduced==j).all(0)
        flags[prefix+"final_mixed"] = F & (reduced!=reduced[:1]).any(0)
    return flags


def estimates(data,draws=20000):
    rng=np.random.Generator(np.random.PCG64(20261217))
    ids=rng.integers(32,size=(draws,32))
    weights=np.stack([(ids==j).sum(1) for j in range(32)],1).astype(float)/32
    for task,e in enumerate(TASKS):
        for scheme,name in enumerate((*SCHEMES,"all")):
            for arm,rule in enumerate(RULES):
                full = rule.endswith(("_full","_continuation"))
                if name=="all":
                    numbers=intersection({k:v[:,:,task,arm] for k,v in data.items()},full)
                else:
                    numbers=measures({k:v[scheme,:,task,arm] for k,v in data.items()},full)
                block=np.stack([v.mean(1) for v in numbers.values()])
                missing=np.count_nonzero(~np.isfinite(block),axis=1)
                sample=np.einsum("ij,kj->ki",weights,block,optimize=False)
                lo,hi=np.quantile(sample,[.025,.975],axis=1)
                for i,k in enumerate(numbers):
                    point=(None,)*3 if missing[i] else (float(block[i].mean()),float(lo[i]),float(hi[i]))
                    yield (e,name,rule,k,int(missing[i]),*point)


def compare(table,rows):
    with table.open(encoding="utf-8-sig",newline="") as f:
        expected={}
        for r in csv.DictReader(f):
            k=tuple(r[x] for x in HEADER[:4])
            need(r["blocks"]=="32" and k not in expected,"Duplicate or incomplete row")
            expected[k]=[r[s] for s in HEADER[4:]]
    for row in rows:
        ref=expected.pop(row[:4])
        need(int(ref[0])==row[4],"Changed availability")
        for actual,target in zip(row[5:],ref[1:],strict=True):
            if actual is None:
                need(target=="","Missing block ignored")
            else:
                close(actual,float(target)," ".join(row[:4]))
    need(not expected,"Unmatched summaries")


def main(root,interventions,out):
    data,trace=read(root/"distances.npz")
    count=matched(data,interventions)
    series=examples(data,trace)
    rows=list(estimates(data))
    compare(root/"paired.csv",rows)
    if out:
        out.mkdir(parents=True,exist_ok=False)
        with (out/"distances.csv").open("x",encoding="ascii",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(HEADER)
            writer.writerows(rows)
    print(count,"matched starts including paired policies,",series,"histories,",len(rows),"estimates")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--interventions",type=Path,required=True)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    main(Path(__file__).resolve().parent,args.interventions,args.out)
