"""Effect of regrouping the same Jets policies, with paired, descriptive counts only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import export_wave10_width as w
from pde_wm.wave10.study import write_csv

s, need = w.s, w.need
# N and F each supply their own zero. Never count F's extra C and S in the union.
GROUPS = {"P":tuple(range(5)), "R":tuple(range(5,10)), "NF":(10,11,12,13,14,15)}
CONTROLS = (("P","R"),("P","NF"),("R","NF"))
TABLES = ("risk_blocks","risk","trace","timing","prefix")


def pair(k):
    a,b=w.PAIRS[k]
    left,p=w.SLOTS[a]
    right,q=w.SLOTS[b]
    need(p==q,"Unmatched policy")
    return dict(left=left,right=right,arm=s.ARMS[p])


def triangle(when):
    """For three histories, the first differing sample must separate at least two pairs."""
    dates=np.where(when==-1,s.H+1,when)
    for policy in range(3):
        indices=[]
        for x,y in ("RN","RF","NF"):
            indices.append(w.PAIRS.index((w.SLOTS.index((x,policy)),w.SLOTS.index((y,policy)))))
        z=dates[:,indices]
        need(((z==z.min(axis=1,keepdims=True)).sum(axis=1)>=2).all(),"Inconsistent first disagreement")


def risk(first):
    """Propagate all four failure modes, including aborts and invalid zero references."""
    need(first.ndim==4 and first.shape[1:]==(18,s.N,4),"Unexpected alarm dimensions")
    time=np.where(first==-1,s.H+1,first).min(-1)
    flags={k:time[:,idx].min(1) for k,idx in GROUPS.items()}
    by_block=[]
    summary=[]
    for horizon in s.ENDS:
        events={k:v<=horizon for k,v in flags.items()}
        for a,b in CONTROLS:
            events["added_"+a+"_"+b]=~events[a]&events[b]
            events["lost_"+a+"_"+b]=events[a]&~events[b]
        events["zero_disagree"]=(time[:,10]<=horizon)^(time[:,14]<=horizon)
        counts={k:v.sum(1) for k,v in events.items()}
        for i in range(len(first)):
            ds,seed=s.BLOCKS[i]
            by_block.append(dict(block=i,dataset=ds,training=seed,order=w.study.ORDERS[i%6],horizon=horizon,
                                 **{k:int(v[i]) for k,v in counts.items()}))
        summary.append(dict(horizon=horizon,blocks=len(first),starts=len(first)*s.N,
                            **{k:int(v.sum()) for k,v in counts.items()},
                            **{k+"_blocks":int(np.count_nonzero(v)) for k,v in counts.items()}))
    return by_block,summary


def comparison(a,b):
    """Every changed position counts. No paired mean if either side has a missing value."""
    need(a.shape==b.shape and a.ndim==2,"Expected two block by start matrices")
    finite=np.isfinite(a)&np.isfinite(b)
    changed=(a!=b)&~(np.isnan(a)&np.isnan(b))
    missing=np.isfinite(a)^np.isfinite(b)
    diff=b.astype(np.float64)-a.astype(np.float64)
    ok=finite.all()
    return dict(starts=a.size,changed=int(changed.sum()),changed_blocks=int(changed.any(1).sum()),
                invalid=int((~finite).sum()),one_invalid=int(missing.sum()),
                left_mean=float(a.mean(dtype=np.float64)) if np.isfinite(a).all() else None,
                right_mean=float(b.mean(dtype=np.float64)) if np.isfinite(b).all() else None,
                difference=float(diff.mean()) if ok else None,
                max_abs=float(np.abs(diff).max()) if ok else None)


def prefixes(costs):
    """All four recorded endpoints plus the denominator separately for each pair."""
    result=[]
    for k,(left,right) in enumerate(w.PAIRS):
        group=pair(k)
        def value(index,field):
            if field=="reference":
                zero=w.SLOTS.index((w.SLOTS[index][0],0))
                return costs[:,zero,:,:,0]
            return costs[:,index,:,:,w.ref.KEYS.index(field)]
        for field in (*w.ref.KEYS,"reference"):
            a,b=value(left,field),value(right,field)
            for h,level in enumerate(s.ENDS):
                result.append(dict(**group,horizon=level,metric=field,**comparison(a[:,h],b[:,h])))
    return result


def discrepancies(when,hashes):
    triangle(when)
    n=len(when)
    summary=[]
    hist=[]
    for k,(left,right) in enumerate(w.PAIRS):
        for j,name in enumerate(w.NAMES):
            key=dict(**pair(k),signal=name)
            x=when[:,k,:,j]
            available=(x!=-2).all(axis=1)
            need(np.all(available==(x!=-2).any(axis=1)),"Partial trace availability")
            same=(hashes[:,left,j]==hashes[:,right,j]).all(-1)
            need(not ((x>0).any(1)&same).any(),"Unequal records with equal fingerprints")
            pos=x[x>0]
            summary.append(dict(**key,starts=x.size,changed=len(pos),changed_blocks=int((x>0).any(1).sum()),
                                missing=int((x==-2).sum()),same_bytes=int((available&same).sum()),
                                different_bytes=int((available&~same).sum()),missing_blocks=int((~available).sum()),
                                earliest=int(pos.min()) if len(pos) else None))
            dates,nums=np.unique(x,return_counts=True)
            need(nums.sum()==n*s.N,"Missing first times")
            hist.extend(dict(**key,period=int(t),starts=int(count)) for t,count in zip(dates,nums,strict=True))
    return summary,hist


def fingerprints(r):
    if r["metrics"]["aborted"]:
        return np.zeros((18,5,32),np.uint8)
    raw=b"".join(bytes.fromhex(x) for slots in r["fingerprints"] for x in slots)
    return np.frombuffer(raw,np.uint8).reshape(18,5,32)


def summarize(folder,history=None):
    retries=aborts=periods=0
    costs,first,marks,when=[],[],[],[]
    for r,data,t in w.records(folder,history=history):
        aborts+=int(r["metrics"]["aborted"])
        retries+=len(r["earlier_attempts"])
        periods+=r["metrics"]["periods"]
        costs.append(data["costs"])
        first.append(data["first"])
        marks.append(fingerprints(r))
        when.append(t)
    need(len(when)==320 and periods==(320-aborts)*1664000,"Incomplete replay")
    trace,hist=discrepancies(np.stack(when),np.stack(marks))
    blocks,stats=risk(np.stack(first))
    prefix=prefixes(np.stack(costs))
    need(len(blocks)==1600 and len(stats)==5 and len(trace)==80 and len(prefix)==400 and
         all(x["missing"]==aborts*s.N for x in trace),"Incomplete paired comparison")
    for name,rows in zip(TABLES,(blocks,stats,trace,hist,prefix),strict=True):
        write_csv(folder/(name+".csv"),rows)
    info=dict(blocks=len(when),starts=len(when)*s.N,periods=periods,numerical_aborts=aborts,
              previous_attempts=retries,orders=list(w.study.ORDERS),pairs=len(w.PAIRS),
              signals=list(w.NAMES),new_independent_tests=0,commit=w.VERSION[0])
    (folder/"validation.json").write_bytes((json.dumps(info,indent=2,allow_nan=False)+"\n").encode())
    print(json.dumps(info),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=w.DEST)
    p.add_argument("--history",type=Path)
    args=p.parse_args()
    summarize(args.out,args.history)
