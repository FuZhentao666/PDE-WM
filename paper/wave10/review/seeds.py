"""Independently recount the sensitivity to reuse of training generator states."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

ENVS=("cg_burgers","cg_ac","cg_ks")
FITS=("ph","ph.fixed","free","lowrank","gru")
DIRECT=("half.direct","half.contrast","half.state","half.fir","half.adaptive_linear")
PAIRS=(("half.direct","zero"),("half.direct","half.adaptive_linear"),
       ("half.direct","half.contrast"),("half.direct","half.fir"),("half.contrast","half.fir"),
       ("half.contrast","half.state"),("ph","linear"),("ph","ph.fixed"),("ph","free"))
BLOCKS=tuple(1201+2*i for i in range(32))
CHANGED=tuple(1000+i for i in (211,223,227,229,233,239,241,251))
AFFECTED=[BLOCKS.index(i) for i in CHANGED]
DESIGNS=(("direct","policy1"),("direct","policy8"),("direct","scratch8"),("direct","onpolicy"),
         ("state","policy8"),("state","joint8"),("contrast","policy8"),("contrast","joint8"))
SCALES=(.1,.25,.5,.75)
RULES=("original","drive","sample")
H=(20,50,100,200,500)
B=20000
SEED=20261217


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def verify_schedule():
    early=tuple(50000+k+1000*e for k in (211,223,227,229,233,239,241,251) for e in range(1,61))
    original=tuple(50000+k+1000*e for k in BLOCKS for e in range(1,61))
    later=tuple(200000000+1000*k+e if k in CHANGED and e<60 else 50000+k+1000*e
                for k in BLOCKS for e in range(1,61))
    need(len(set(original))==len(set(later))==1920 and len(set(early)&set(original))==472 and
         len(set(early[:300])&set(original))==295 and not set(early)&set(later),"Epoch assignment error")
    n=[*range(32),*range(17,49)]
    need(len(set(n))==49 and len(set(n[:32]+list(range(49,64))+n[47:]))==64 and
         len(set(n[:17]+list(range(64,79))+n[32:]))==64,"Incorrect development schedule")


def receipts(epochs,inputs):
    need(epochs.shape==(3,8,4,60) and epochs.dtype.kind=="i" and
         inputs.shape==(3,32,3,32) and inputs.dtype==np.uint8,"Wrong input receipts")
    for j,t in enumerate(CHANGED):
        target=[200000000+t*1000+i for i in range(1,60)]+[110000+t]
        need(np.all(epochs[:,j]==np.asarray(target)),"Wrong actual training seed")
    altered=np.any(inputs!=inputs[:1],axis=-1)
    expected=np.zeros_like(altered)
    expected[1,:15,1]=True
    expected[2,17:,[0,2]]=True
    need(np.array_equal(expected,altered),"Unintended batch change")


def read(path,fields):
    d={}
    with path.open(encoding="utf8",newline="") as f:
        for r in csv.DictReader(f):
            key=tuple(r[k] for k in fields.split())
            need(key not in d,"Duplicate "+path.name)
            d[key]=r
    return d


def save(path,rows):
    with path.open("x",encoding="ascii",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def compare(x,reference,label):
    if not math.isfinite(x):
        need(not reference,"A missing result was filled in "+str(label))
    else:
        need(reference!="" and math.isclose(x,float(reference),abs_tol=1.e-10,rel_tol=2.e-8),
             f"Changed {label}, got {x} vs {reference}")


def gain(c,z):
    with np.errstate(invalid="ignore",divide="ignore",over="ignore"):
        return np.where(np.isfinite(z)&(z>0),100.*((z-c)/z),np.nan)


def tails(g):
    # Last dimension holds starts. Preserve missing values even outside the tail.
    k,r=divmod(g.shape[-1],10)
    q=np.sort(g,axis=-1)
    valid=np.isfinite(q).all(axis=-1)
    x=np.where(valid,q[...,:k+int(r>0)].mean(axis=-1),np.nan)
    y=np.where(valid,(q[...,:k].sum(axis=-1)+q[...,k]*(r/10))/(k+r/10),np.nan)
    return x,y


def unpack(a):
    # Each 256-vector is one evaluation block.
    c,z,nat,z_nat,z_fail,z_short,early,physical,numeric,latent=np.moveaxis(a,-1,0)
    for v in (z_fail,z_short,early):
        need(np.isin(v,[0.,1.]).all(),"Malformed flag")
    for v in (physical,numeric,latent):
        need(np.all((v==-1)|((v>=1)&(v<=100)&(v==np.floor(v)))),"Invalid event time")
    common=(z_fail+z_short+early>0)|(physical>0)|(numeric>0)
    flags=dict(physical=physical>0,numerical=numeric>0,latent=latent>0)
    return ((c,z),(nat,z_nat)),common,flags


def evaluate(cost,zero,base,flags):
    g=gain(cost,zero)
    common=base|~np.isfinite(g)
    all_flags=dict(**flags,common=common,failure=common|flags["latent"],invalid=~np.isfinite(g),
                   adverse=(g<0)|~np.isfinite(g))
    w,c=tails(g)
    metrics=dict(gain=g.mean(-1),cost=cost.mean(-1),worst10=w,cvar10=c,
                 **{k:v.mean(axis=-1) for k,v in all_flags.items()})
    paths=np.stack((cost,common,flags["latent"]),axis=-1)
    return metrics,paths


def resample(earlier,revised,ids):
    idx=np.random.default_rng(SEED).integers(len(ids),size=(B,len(ids)))
    for key,x in (("original",earlier),("revised",revised),("change",revised-earlier)):
        v=x[ids]
        invalid=int(np.count_nonzero(~np.isfinite(v)))
        if invalid:
            yield key,invalid,math.nan,math.nan,math.nan
        else:
            low,high=np.quantile(v[idx].mean(-1),[.025,.975])
            yield key,0,float(v.mean()),float(low),float(high)


def block_effects(a,root):
    need(a.shape==(3,5,2,40,256,10),"Wrong external dimensions")
    ref=read(root/"paired.csv","env arm horizon objective scope metric")
    updated={}
    for i,e in enumerate(ENVS):
        for j,arm in enumerate(FITS):
            for k,h in enumerate((20,100)):
                v=a[i,j,k]
                need(np.array_equal(v[:,:,[1,3,4,5]],a[i,0,k][:,:,[1,3,4,5]],equal_nan=True)
                     and np.array_equal(v[32:,:,[1,3,4,5]],v[AFFECTED][...,[1,3,4,5]],equal_nan=True),
                     "Different zero control")
                costs,base,flags=unpack(v)
                for obj,pair in zip(("project","native"),costs,strict=True):
                    stats,paths=evaluate(*pair,base,flags)
                    if obj=="project" and h==100:
                        updated[e,arm]=paths
                    for name,raw in stats.items():
                        new=raw[:32].copy()
                        new[AFFECTED]=raw[32:]
                        for scope,ids in (("affected",AFFECTED),("all",list(range(32)))):
                            key=(e,arm,str(h),obj,scope,name)
                            r=ref.pop(key)
                            need(int(r["blocks"])==len(ids),"Wrong block count")
                            for side,missing,val,lo,hi in resample(raw[:32],new,ids):
                                need(int(r[side+"_missing"])==missing,"Changed coverage")
                                for x,col in ((val,side),(lo,side+"_low"),(hi,side+"_high")):
                                    compare(x,r[col],key)
    need(not ref,"Unexpected sensitivity rows")
    return updated


def external(updated,original,root):
    events=read(root/"events.csv","env dataset first second")
    decisions=read(root/"decisions.csv","env first second")
    outputs=[]
    for e in ENVS:
        data={arm:original[f"control_{e}_{arm}"] for arm in (*DIRECT,"zero","linear",*FITS[:3])}
        for k,v in data.items():
            need(v.shape==(32,256,3) and np.isin(v[...,1:],[0,1]).all(),"Bad reference panel")
            if k in FITS:
                need(np.array_equal(v,updated[e,k][:32],equal_nan=True),"Original receipt diverges")
        z=data["zero"][...,0]
        metrics={}
        for side in ("original","revised"):
            metrics[side]={}
            for k,v in data.items():
                row=v.copy()
                if side=="revised" and k in FITS:
                    row[AFFECTED]=updated[e,k][32:]
                g=gain(row[...,0],z)
                common=(row[...,1]>0)|~np.isfinite(g)|(data["zero"][...,1]>0)
                metrics[side][k]=(g,common,common|(row[...,2]>0))
        for u,v in PAIRS:
            for first,second in ((u,v),(v,u)):
                d=decisions.pop((e,first,second))
                wins={}
                for side,arms in metrics.items():
                    x,b,c=arms[first]
                    y,q,r=arms[second]
                    valid=~(b|q).any(-1)
                    strict=~(c|r).any(-1)
                    diff=np.array([math.fsum(row)/256 if np.isfinite(row).all() else np.nan for row in x-y])
                    w=(diff>0)&valid
                    expanded=(diff>0)&strict
                    need(int(d[side])==int(w.sum()) and int(d[side+"_expanded"])==int(expanded.sum()),
                         "Changed direction")
                    wins[side]=w
                    for j in range(32):
                        key=(e,str(416701+257*j),first,second)
                        observation=events[key]
                        compare(diff[j],observation[side+"_gain_pp"],key)
                        touched=first in FITS or second in FITS
                        need(int(observation["label"])==BLOCKS[j] and
                             int(observation["exposed"])==int(touched and j in AFFECTED) and
                             int(observation[side+"_win"])==int(w[j]) and
                             int(observation[side+"_expanded_win"])==int(expanded[j]) and
                             int(observation[side+"_alarms"])==int((b[j]|q[j]).sum()) and
                             int(observation[side+"_expanded_alarms"])==int((c[j]|r[j]).sum()),
                             "Changed block eligibility")
                        if side=="revised":
                            events.pop(key)
                x,y=wins.values()
                ids=AFFECTED if first in FITS or second in FITS else []
                low=int(x.sum()-x[ids].sum())
                need(int(d["low"])==low and int(d["high"])==low+len(ids) and
                     int((~x&y).sum())==int(d["gained"]) and int((x&~y).sum())==int(d["lost"]) and
                     int(d["threshold_changed"])==int((x.sum()>=26)!=(y.sum()>=26)),"Vote change inconsistent")
                outputs.append(dict(env=e,first=first,second=second,**{side+"_"+str(j):int(w[j])
                               for side,w in wins.items() for j in range(32)}))
    need(not events and not decisions and len(outputs)==54,"Missing ballots")
    return outputs


def development_row(a,z,h,ix):
    c=a[:,H.index(h)]
    g=gain(c,z)
    physical,latent,nonfinite=[(t>0)&(t<=h) for t in a[:,5:8].T]
    alarm=physical|latent|nonfinite
    invalid=~np.isfinite(g)
    flags=dict(physical=physical,latent=latent,nonfinite=nonfinite,alarm=alarm,
               invalid=invalid,failure=alarm|invalid,adverse=(g<0)|invalid)
    stats={name:x[ix].mean(1) if np.isfinite(x).all() else np.full(len(ix),np.nan)
           for name,x in dict(gain=g,cost=c,zero_cost=z,**flags).items()}
    if np.isfinite(g).all():
        stats["worst10"],stats["cvar10"]=tails(g[ix])
    else:
        stats["worst10"]=stats["cvar10"]=np.full(len(ix),np.nan)
    return flags,stats


def development(a,z,root,B=B):
    need(a.shape==(3,8,4,32,9) and z.shape==(32,5),"Wrong development dimensions")
    times=a[...,5:8]
    need(np.all((times==-1)|((times>=1)&(times<=500)&(times==np.floor(times)))),"Bad alarm time")
    fields="objective coverage scale horizon rule metric"
    endpoints,changes,counts=[read(root/(k+".csv"),fields) for k in ("endpoints","changes","discordance")]
    alarms=read(root/"first_events.csv","objective coverage scale rule start")
    indices=np.random.default_rng(np.random.SeedSequence(SEED).spawn(3)[-1]).integers(32,size=(B,32))
    ix=np.vstack((np.arange(32),indices))

    def verify(key,r,x):
        compare(x[0],r["estimate"],key)
        bounds=np.quantile(x[1:],[.025,.975]) if np.isfinite(x[0]) else (math.nan,math.nan)
        for k,v in zip(("low","high"),bounds,strict=True):
            compare(v,r[k],key)

    summary=[]
    for i,(obj,mode) in enumerate(DESIGNS):
        for j,g in enumerate(SCALES):
            tag=(obj,mode,str(g))
            for k,rule in enumerate(RULES):
                for t,v in enumerate(a[k,i,j]):
                    r=alarms.pop((*tag,rule,str(t)))
                    seq=[int(y) for y in v[5:]]
                    when=min((y for y in seq[:3] if y>0),default=-1)
                    need([int(r[l]) for l in ("first_physical","first_latent","first_nonfinite",
                         "first_module","first_any")]==seq+[when],"Wrong first event")
            for q,h in enumerate(H):
                for k,rule in enumerate(RULES):
                    flags,stats=development_row(a[k,i,j],z[:,q],h,ix)
                    if k==0:
                        base,original=flags,stats
                    for m,x in stats.items():
                        row=(*tag,str(h),rule,m)
                        verify(row,endpoints.pop(row),x)
                        if k:
                            verify(row,changes.pop(row),x-original[m])
                    if k:
                        for m,y in flags.items():
                            x=base[m]
                            r=counts.pop((*tag,str(h),rule,m))
                            need([int(r[name]) for name in ("original","revised","new","resolved")]==
                                 [int(f.sum()) for f in (x,y,~x&y,x&~y)],"Incorrect alarm switches")
                    summary.append(dict(objective=obj,coverage=mode,scale=g,horizon=h,rule=rule,
                                   **{m:(x[0] if np.isfinite(x[0]) else "") for m,x in stats.items()}))
    need(not any((endpoints,changes,counts,alarms)) and len(summary)==480,"Missing development inputs")
    return summary


def main(root,ballots,out):
    verify_schedule()
    with np.load(root/"trials.npz",allow_pickle=False) as arrays,np.load(ballots,allow_pickle=False) as old:
        need(set(arrays.files)=={"external","pilot","zero","epochs","inputs"},"Bad input fields")
        receipts(arrays["epochs"],arrays["inputs"])
        for i,e in enumerate(ENVS):
            need(np.array_equal(arrays["external"][i,0,1,:32,:,1],
                                old["control_"+e+"_zero"][...,0],equal_nan=True),"Different baseline inputs")
        updated=block_effects(arrays["external"],root)
        votes=external(updated,old,root)
        controls=development(arrays["pilot"],arrays["zero"],root)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"votes.csv",votes)
    save(out/"pilot.csv",controls)
    print("Checked 1728 original and 1728 revised votes, 1320 paired summaries and 480 pilot cells")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ballots",type=Path,required=True)
    args=p.parse_args()
    main(Path(__file__).resolve().parent,args.ballots,args.out)
