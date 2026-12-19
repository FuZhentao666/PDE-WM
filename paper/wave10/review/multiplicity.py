"""Independent count of block decisions from reduced observations. Standard Python only."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path


SIZES={"replication":53,"phase":32,"return":16,"cg_blocks":54,"ks_blocks":32,"signed_replay":4}
PANELS={"replication":(511013,137),"phase":(7100399,971),"return":(511013,137),
        "cg_blocks":(416701,257),"ks_blocks":(871211,151),"signed_replay":(103271003,317)}
GRIDS={"replication":{"ks":7,"jets":23,"turb":23},"phase":{"jets":16,"turb":16},
       "return":{"jets":8,"turb":8},"cg_blocks":{"cg_burgers":18,"cg_ac":18,"cg_ks":18},
       "ks_blocks":{"ks":32},"signed_replay":{"jets":2,"turb":2}}
PHASE=("orientation","fixed_response","period_and_sign","reverse","phase_boundary","lag_boundary",
       "lag_quarter","nominal_zero","nominal_supervised","nominal_matched_supervised",
       "matched_nominal_supervised","nominal_larger_supervised","nominal_diagonal","nominal_isotropic",
       "nominal_unadjusted","equal_effort")
EVENTS=("crossed_feedback","leading_direction","boundary_gap","positive_w90",
        "beats_fixed_w","beats_supervised","beats_learned_load","beats_field")
LABELS=("family","environment","event_or_left","right")
ALL=sum(SIZES.values())


def need(ok,message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        labels=reader.fieldnames
        need(labels and len(set(labels))==len(labels),"Invalid header")
        for r in reader:
            need(None not in r and None not in r.values(),"Ragged data")
            yield r


def scalar(v):
    if v in ("",None):
        return None
    x=float(v)
    need(math.isfinite(x),"Nonfinite margin")
    return x


def dataset(key,x):
    initial,stride=PANELS[key]
    i,r=divmod(int(x)-initial,stride)
    need(r==0 and 0<=i<32,"Unassigned block")
    return i


def event(s,r):
    i=dataset(s,r["dataset"])
    if s=="replication":
        need(int(r["training_label"])==601+2*i,"Wrong training pair")
        task,a,b=r["environment"],r["left"],r["right"]
        missed=int(r["failed_starts"])
        x,y=scalar(r["first"]),scalar(r["second"])
        wins=x is not None and x>(.5 if a=="reversal" else 0.)
        if a=="withdrawal":
            wins=wins and y is not None and y<0.
        else:
            need(y is None,"Unexpected second requirement")
    elif s=="phase":
        task,a,b=r["environment"],r["name"],""
        missed=int(r["failed_starts"])
        j=PHASE.index(a)
        margins=[scalar(x) for x in json.loads(r["margins_pp"])]
        need(len(margins)==([4,4,8,4,4,4,4]+[1]*9)[j] and int(r["event"])==j+1,"Wrong phase test")
        value=min(margins) if None not in margins else None
        need(value==scalar(r["min_margin_pp"]),"Incorrect minimum")
        wins=value is not None and value>0
    elif s=="cg_blocks":
        task,a,b=r["env"],r["first"],r["second"]
        need(int(r["label"])==1201+2*i,"Wrong external fit")
        missed=int(r["alarms"])
        g=scalar(r["gain_pp"])
        wins=g is not None and g>0
    elif s=="ks_blocks":
        task,a,b="ks","/".join(r[k] for k in ("event","model","observer","variant")),""
        need(int(r["label"])==1701+2*i,"Changed history pair")
        missed=int(r["alarms"])
        k={"reversal":3,"refit":3,"fir":4,"recursive":2,"planning":3}[r["event"]]
        values=[scalar(r[f"margin{j}"]) for j in range(1,5)]
        finite=None not in values[:k]
        need(all(x is None for x in values[k:]) and finite==int(r["finite"]),"Misaligned history margins")
        wins=finite and min(values[:k])>0
    elif s=="signed_replay":
        task,a,b=r["environment"],r["source"],""
        need(int(r["n"])==256 and int(r["horizon"])==500 and 0<=int(r["successes"])<=256,
             "Unexpected signed experiment")
        missed=int(r["failed"])
        wins=int(r["successes"])>=13
    else:
        raise ValueError("Unknown trial family")
    need(0<=missed<=256,"Invalid failure count")
    return (s,task,a,b),i,int(not missed and wins)


def feedback_group(rows):
    # The threshold rule requires all arms in each comparator class to lose to W.
    def row(label,stage="utility"):
        return rows[stage,label,""]
    def gain(d):
        x=scalar(d["gain"])
        return x is not None and x>0.
    def clean(d):
        return d["any_event"]!="" and scalar(d["any_event"])==0.
    result=[True]*8
    for stage in ("stress","refine"):
        for j in range(3):
            result[j]&=clean(row("zero",stage))
        for p in ("W_","E_"):
            def arm(case):
                return row(p+case,stage)
            for name in ("g80","high_out_low_return"):
                result[0]&=clean(arm(name)) and gain(arm(name))
            for name in ("low_out_high_return","g120"):
                result[0]&=scalar(arm(name)["excess"])>.5
            result[1]&=clean(arm("lead")) and gain(arm("lead")) and scalar(arm("perp")["excess"])>.5
            result[2]&=scalar(arm("g101")["any_event"])<.05 and scalar(arm("g120")["held_before_excess"])>.5
    w=row("W_g90")
    result[3]=clean(w) and clean(row("zero")) and gain(w)
    peers=[["W_base","W_constant14","W_onehalf"],["E_base","E_constant14","E_onehalf","E_g90"],
           [f"{a}_{b}" for a in ("G","L") for b in ("50","100","150")],
           [f"{a}_{c}_{b}" for a in ("C","F") for c in ("history","forcing_span") for b in ("25","50")]]
    for j,choices in enumerate(peers,4):
        result[j]=result[3] and all(clean(row(a)) and gain(rows["utility","W_g90",a]) for a in choices)
    return dict(zip(EVENTS,map(int,result)))


def feedback(rows):
    by_label=defaultdict(dict)
    for r in rows:
        i=dataset("return",r["train_ds"])
        need(r["env"] in GRIDS["return"] and int(r["training"])==601+2*i and
             int(r["n"])==256 and int(r["h"])==500 and int(r["ds"])==83102801+211*i and
             int(r["evaluation"])==93112901+211*i,"Wrong feedback block")
        k=r["stage"],r["arm"],r["other"]
        block=by_label[r["env"],i]
        need(k not in block and int(r["refine"])==(4 if k[0]=="refine" else 2),"Repeated feedback estimate")
        block[k]=r
    for (e,i),v in by_label.items():
        need(len(v)==87,"Feedback panel is incomplete")
        for label,won in feedback_group(v).items():
            yield ("return",e,label,""),i,won


def parse(source):
    observed={}
    for s,rows in source.items():
        stream=feedback(rows) if s=="return" else (event(s,r) for r in rows)
        for key,i,won in stream:
            members=observed.setdefault(key,{})
            need(i not in members,"Repeated vote")
            members[i]=won
    counts=Counter(k[:2] for k in observed)
    need(counts=={(s,t):n for s in source for t,n in GRIDS[s].items()},"Missing test")
    need(all(set(v)==set(range(32)) for v in observed.values()),"Missing block")
    return {k:tuple(v[i] for i in range(32)) for k,v in sorted(observed.items())}


@lru_cache(None)
def exact(w,f):
    need(0<=w<=32 and f>0,"Invalid count")
    choose={j:math.comb(32,j) for j in range(w,33)}
    numerator=sum(choose.values())
    p=numerator/2**32
    if w:
        # Largest dyadic point for which the binomial upper tail is at most 1/(20 f).
        scale=2**60
        lo,hi=0,scale
        while hi-lo>1:
            x=(lo+hi)//2
            tail=sum(a*x**j*(scale-x)**(32-j) for j,a in choose.items())
            if tail*(20*f)<=scale**32:
                lo=x
            else:
                hi=x
        lower=lo/scale
    else:
        lower=0.
    return p,min(1.,f*p),lower,int(20*f*numerator<=2**32)


@lru_cache(None)
def minimum(f):
    return min(w for w in range(33) if 20*f*sum(math.comb(32,j) for j in range(w,33))<=2**32)


def conclusions(votes):
    for k,obs in votes.items():
        w=sum(obs)
        f=SIZES[k[0]]
        p,q,L,d=exact(w,f)
        _,r,B,v=exact(w,ALL)
        need((L>.5)==bool(d) and (B>.5)==bool(v) and d>=v,"Decision inconsistency")
        yield dict(zip(LABELS,k),wins=w,blocks=32,raw_p=p,original_size=f,adjusted_p=q,lower=L,
                   passes=d,all_size=ALL,all_adjusted_p=r,all_lower=B,all_passes=v,changes=d-v,
                   threshold=minimum(f),all_threshold=minimum(ALL),
                   spare=w-minimum(f) if d else None,all_spare=w-minimum(ALL) if v else None,
                   flips=w-minimum(f)+1 if d else minimum(f)-w,
                   all_flips=w-minimum(ALL)+1 if v else minimum(ALL)-w)


def match(archive,rows):
    references={tuple(x[k] for k in LABELS):x for x in rows}
    for p in archive:
        key=tuple(p[k] for k in LABELS)
        need(key in references,"Unexpected reference")
        row=references.pop(key)
        for field in ("wins","blocks","original_size","all_size","passes","all_passes","changes"):
            need(int(p[field])==row[field],"Count or threshold mismatch")
        for field in ("raw_p","adjusted_p","lower","all_adjusted_p","all_lower"):
            need(math.isclose(float(p[field]),row[field],rel_tol=1.e-11,abs_tol=1.e-13),"Changed inference")
    need(not references,"Missing reference entries")


def common_changes(items,kmax):
    """Worst-case number of lost results under k common index changes within one seed grid."""
    affected=[(mask,spare) for mask,spare in items if 0<=spare<kmax]
    out=[(0,())]
    for r in range(1,kmax+1):
        best=(-1,())
        for indices in combinations(range(32),r):
            bits=sum(1<<x for x in indices)
            f=sum((bits&mask).bit_count()>spare for mask,spare in affected)
            if f>best[0]:
                best=(f,indices)
        out.append(best)
    return out


def fragility(votes,pooled=False,kmax=4):
    # A failed label keeps its place in the denominator. Shared fits are grouped together.
    grids=defaultdict(list)
    for key,obs in votes.items():
        threshold=minimum(ALL if pooled else SIZES[key[0]])
        mask=sum(int(o)<<i for i,o in enumerate(obs))
        grids[PANELS[key[0]]].append((mask,sum(obs)-threshold))
    pool=[None]*(kmax+1)
    pool[0]=(0,())
    for (base,step),items in sorted(grids.items()):
        best=common_changes(items,kmax)
        nxt=[None]*(kmax+1)
        for k,(lost,idx) in enumerate(best):
            for j,old in enumerate(pool[:kmax+1-k]):
                if old is None:
                    continue
                value=(old[0]+lost,old[1]+tuple(base+step*i for i in idx))
                if nxt[k+j] is None or nxt[k+j][0]<value[0]:
                    nxt[k+j]=value
        pool=nxt
    spare=[s for values in grids.values() for mask,s in values if s>=0]
    for j,(dropped,keys) in enumerate(pool):
        worst=len(spare)-dropped
        separate=sum(v>=j for v in spare)
        need(worst>=separate,"Shared changes cannot be worse than separate ones")
        yield dict(correction="191" if pooled else "registered",labels_changed=j,initial=len(spare),
                   per_test_min=separate,common_min=worst,affected=" ".join(map(str,keys)))


def write(path,rows):
    with path.open("x",encoding="ascii",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(root,out=None):
    inv=json.loads((root/"inventory.json").read_bytes())
    for file in (*SIZES,"reference"):
        name=file+".csv"
        need(hashlib.sha256((root/name).read_bytes()).hexdigest()==inv[name],"Changed "+name)
    votes=parse({s:read(root/(s+".csv")) for s in SIZES})
    rows=list(conclusions(votes))
    match(read(root/"reference.csv"),rows)
    limits=[x for mode in (False,True) for x in fragility(votes,mode)]
    if out:
        out.mkdir(exist_ok=False,parents=True)
        write(out/"decisions.csv",rows)
        write(out/"sensitivity.csv",limits)
        write(out/"votes.csv",[dict(zip(LABELS,k),**{f"block_{i}":s for i,s in enumerate(v)})
                               for k,v in votes.items()])
    print(len(rows),"tests from",32*len(rows),"block decisions")
    subset=[r for r in rows if r["family"]=="replication" and r["event_or_left"]=="contrast"]
    need(len(subset)==12,"Incomplete primary tests")
    print("Smallest number of vote changes affecting any primary test",min(r["flips"] for r in subset),
          "under its own correction,",min(r["all_flips"] for r in subset),"at 191")
    for s in SIZES:
        group=[r for r in rows if r["family"]==s]
        print(s,"registered",sum(r["passes"] for r in group),"of",len(group),
              "threshold",minimum(SIZES[s]),"retained at 191",sum(r["all_passes"] for r in group))
    for r in limits:
        print(r["correction"],r["labels_changed"],"common changes, at least",r["common_min"],"pass")
    return rows,limits


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    run(Path(__file__).resolve().parent,parser.parse_args().out)
