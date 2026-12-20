"""Separate a randomized choice of a fixed inspection set from adaptive inspection."""
import argparse
import gzip
import json
from pathlib import Path
from fractions import Fraction as F

if __package__:
    from . import risk_query as q
else:
    import risk_query as q

need,base,rt=q.need,q.base,q.rt


def harmonic(prices):
    return 1/sum(F(1,m) for m in prices)


def star(target,tests,lo,hi):
    if len(tests)!=4:
        return None
    isolated=target if target.bit_count()==1 else q.ALL^target
    if isolated.bit_count()!=1:
        return None
    i=isolated.bit_length()-1
    selected=[i]+[i^(1<<k) for k in range(4)]
    x=[lo[v] for v in selected]
    y=[hi[v] for v in selected]
    return dict(center=i,det_lo=min(x),det_hi=min(y),mix_lo=harmonic(x),mix_hi=harmonic(y))


def comparison(items,adapt,static):
    prior=q.audit(items,adapt)
    events=[]
    stars=[]
    for i,((key,(spec,_,d,data,*_)),s) in enumerate(zip(sorted(items.items()),static,strict=True)):
        tests,target,lo,hi=q.instance(d,data)
        need(s["key"]==list(key) and target==s["target"] and len(s["rules"])==5,"precommit roster")
        q.table(target,s["weights"])
        for k in range(5):
            x=q.check(tests,target,lo,hi,k,s["rules"][k],True)
            a=prior[5*i+k]
            need(a["k"]==k and a["fit"]==spec["fit"] and a["t"]==spec["t"] and a["start"]==spec["start"],"order")
            need(x["det_lo"]==a["fixed_det_lo"] and x["det_hi"]==a["fixed_det_hi"] and
                 x["mix_lo"]<=a["fixed_mix_hi"] and x["mix_hi"]>=a["mix_lo"],"dominance")
            y=star(target,tests,lo,hi) if k==3 else None
            if y:
                for v in (a,x):
                    need(v["det_lo"]==y["det_lo"] and v["det_hi"]==y["det_hi"] and
                         y["mix_lo"]>=v["mix_lo"] and y["mix_hi"]<=v["mix_hi"],"harmonic check")
                stars.append(dict(spec,**y))
            events.append(dict(spec,k=k,pre_lo=x["mix_lo"],pre_hi=x["mix_hi"],
                               adaptive_lo=a["mix_lo"],adaptive_hi=a["mix_hi"],
                               benefit_lo=max(0,x["mix_lo"]-a["mix_hi"]),
                               benefit_hi=x["mix_hi"]-a["mix_lo"],
                               fixed_lo=a["fixed_mix_lo"],fixed_hi=a["fixed_mix_hi"],
                               random_helps=a["fixed_mix_lo"]>x["mix_hi"],
                               adapt_helps=x["mix_lo"]>a["mix_hi"],calls=s["rules"][k]["calls"]))
    return events,stars


def summary(rows):
    for active in (False,True):
        for k in range(5):
            events=[x for x in rows if x["k"]==k and (not active or x["accepted"])]
            d=dict(accepted_only=active,k=k,n=len(events))
            for key in ("random_helps","adapt_helps"):
                d[key]=sum(x[key] for x in events)
            for key in ("pre_lo","pre_hi","adaptive_lo","adaptive_hi","benefit_lo","benefit_hi"):
                a=[x[key] for x in events]
                d["mean_"+key]=F(sum(a),len(a))
                d["max_"+key]=max(a)
            yield d


def review(root,out,generate=False):
    items=base.inventory(root)
    fixed=root/"cube"/"static.json.gz"
    if generate:
        records=q.witness(items,True)
        raw=json.dumps(records,separators=(",",":"),allow_nan=False,sort_keys=True).encode()
        with fixed.open("xb") as f:
            f.write(gzip.compress(raw,mtime=0))
    adapt=json.loads(gzip.decompress((root/"cube"/"query.json.gz").read_bytes()))
    static=json.loads(gzip.decompress(fixed.read_bytes()))
    events,stars=comparison(items,adapt,static)
    for label,rows in (("contrast",events),("groups",summary(events)),("star",stars)):
        rt.write_table(out/("query_"+label+".csv"),map(q.display,rows))
    print("checked",len(events),"deterministic and mixed contrasts",len(stars),"isolated vertices")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--generate",action="store_true")
    args=p.parse_args()
    review(args.root,args.out,args.generate)
