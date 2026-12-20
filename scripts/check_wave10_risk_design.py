"""Exact design-only stress tests for a blocked all-clean risk observation."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/"results/wave10_archive/evidence"
SCALE=10**18


def require(condition):
    if not condition:
        raise ValueError("Invalid cluster size or risk bracket")


def all_clean(sizes,alpha=Fraction(1,20)):
    """Bracket the sharp upper limit in probability, using integer comparisons only."""
    s=sorted(sizes,reverse=True)
    require(bool(s) and all(type(v) is int and v>0 for v in s) and type(alpha) is Fraction and 0<alpha<1)
    total=sum(s)
    prefix=0
    factor=1
    for k,size in enumerate(s,1):
        prefix+=size
        factor*=size
        nxt=s[k] if k<len(s) else 0
        if alpha*factor>=nxt**k:
            require(alpha*factor<size**k)
            break
    # Active cluster survival masses are all equal. Their sum is prefix - n*U.
    def enough(numer):
        slack=prefix*SCALE-total*numer
        return slack>=0 and slack**k*alpha.denominator >= (k*SCALE)**k*factor*alpha.numerator
    lo,hi=0,SCALE
    while hi-lo>1:
        mid=(lo+hi)//2
        if enough(mid):
            lo=mid
        else:
            hi=mid
    require(enough(lo) and not enough(hi))
    return dict(blocks=total,clusters=len(s),active=k,active_blocks=prefix,lower=lo,upper=hi)


def passes(changes,spread):
    n,b=320,256
    require(type(changes) is int and 0<=changes<=b*n)
    q,r=divmod(changes,n)
    p=(b-q)**(n-r)*(b-q-1)**r if spread else max(0,b-changes)*b**(n-1)
    return p*100**n>20*(99*b)**n


def first_fails(spread):
    lo,hi=0,320*256
    while hi-lo>1:
        mid=(lo+hi)//2
        if passes(mid,spread):
            lo=mid
        else:
            hi=mid
    require(passes(lo,spread) and not passes(hi,spread))
    return hi


def calculate():
    scenarios={}
    for size in (0,1,2,3,4,5,10,20,40,80,160,None):
        s=[320] if size is None else [1]*(320-2*size)+[2]*size
        row=all_clean(s)
        equal=all_clean([1]*len(s))
        require(row["upper"]>=equal["lower"])
        scenarios[str(size) if size is not None else "one_cluster"]=dict(
            **row,common_lower=equal["lower"],common_upper=equal["upper"])
    a=scenarios["1"]
    cut=SCALE//100
    require(a["lower"]>cut>a["common_upper"] and scenarios["0"]["upper"]<cut)
    risk=(1+318*Fraction(7,1000))/320
    mass=Fraction(993,1000)**318/2
    require(risk>Fraction(1,100) and mass>Fraction(1,20))
    return dict(observations_used=0,scale=SCALE,alpha="1/20",pairs=scenarios,
                example=dict(risk=str(risk),clean_lower=int(mass*SCALE),clean_upper=int(mass*SCALE)+1),
                first_change_concentrated=first_fails(False),first_change_spread=first_fails(True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=DEST)
    folder=p.parse_args().out
    folder.mkdir(parents=True,exist_ok=True)
    data=calculate()
    (folder/"risk_design.json").write_bytes((json.dumps(data,indent=2)+"\n").encode())
    for k,v in data["pairs"].items():
        print(k,v["clusters"],100*v["lower"]/SCALE,100*v["common_lower"]/SCALE)
    print(data["example"],data["first_change_concentrated"],data["first_change_spread"])
