"""Independent enumeration of all binary response tables with a bounded number of raw-coordinate queries."""
from functools import lru_cache
import argparse
from fractions import Fraction as F
import gzip
import itertools
import json
from pathlib import Path
if __package__:
    from . import risk_query as q
else:
    import risk_query as q

need=q.need
FULL=65535


@lru_cache(None)
def adaptive(tests,k):
    """Close the set of tables under one more query above the root."""
    if k==0 or not tests:
        return frozenset((0,FULL))
    tables=set()
    for j,t in enumerate(tests):
        previous=adaptive(tests[:j]+tests[j+1:],k-1)
        left={a&t for a in previous}
        right={a&(FULL^t) for a in previous}
        tables.update(x+y for x in left for y in right)
    return frozenset(tables)


@lru_cache(None)
def static(tests,k):
    """All functions of one selected subset of coordinates."""
    tables=set()
    for group in itertools.combinations(tests,min(k,len(tests))):
        cells={}
        for i in range(16):
            key=tuple((j>>i)&1 for j in group)
            cells[key]=cells.get(key,0)+(1<<i)
        options=[0]
        for x in cells.values():
            options+=[z+x for z in options]
        tables.update(options)
    return frozenset(tables)


def brute(patterns,target,weights,worst=False):
    # Every 16-bit function has two 8-bit masks. Precompute charges on both halves.
    combine=max if worst else lambda x,y:x+y
    table=[[0],[0]]
    for i,t in enumerate(weights):
        side=table[i//8]
        side+=[combine(j,t) for j in side]
    if target in patterns:
        return 0
    return min(combine(table[0][(target^k)&255],table[1][(target^k)>>8]) for k in patterns)


def compare(items,rows,first):
    scores={}
    for k in range(5):
        for tests in {q.instance(x[2],x[3])[0] for x in items.values()}:
            patterns=(static if first else adaptive)(tests,k)
            scores[len(tests),k]=len(patterns)
    total=0
    for entry,(key,payload) in zip(rows,sorted(items.items()),strict=True):
        need(entry["key"]==list(key),"order")
        tests,target,lo,hi=q.instance(payload[2],payload[3])
        for depth,certificate in enumerate(entry["rules"]):
            report=q.check(tests,target,lo,hi,depth,certificate,first)
            patterns=(static if first else adaptive)(tests,depth)
            prior=certificate["prior"]
            mix=certificate["mixture"]
            need(len(prior)==16 and all(k in patterns for k,v in mix),"unfeasible pattern")
            w=[v*n for v,n in zip(lo,prior)]
            low=brute(patterns,target,w)
            det0=brute(patterns,target,lo,True)
            det1=brute(patterns,target,hi,True)
            costs=[v*sum(n for m,n in mix if ((m>>j)%2)!=((target>>j)%2)) for j,v in enumerate(hi)]
            need(low==report["mix_lo"]*q.MASS and det0==report["det_lo"] and det1==report["det_hi"] and
                 min(det1,F(max(costs),q.MASS))==report["mix_hi"],"enumerated value")
            total+=1
    need(total==715,"completeness")
    return scores


def review(root,out):
    data=q.base.inventory(root)
    outputs=[]
    for name,flag in (("query",False),("static",True)):
        records=json.loads(gzip.decompress((root/"cube"/(name+".json.gz")).read_bytes()))
        scores=compare(data,records,flag)
        for (dimensions,k),n in sorted(scores.items()):
            cases=sum(len(q.instance(x[2],x[3])[0])==dimensions for x in data.values())
            outputs.append(dict(mode=name,axes=dimensions,depth=k,tables=n,events=cases))
        print(name,sorted(scores.items()),flush=True)
    q.rt.write_table(out/"query_enumeration.csv",outputs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    review(a.root,a.out)
