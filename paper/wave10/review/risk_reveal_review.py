"""Reconstruct 2,048 independent future groups and bound conditional sign risk without fitting a model."""
import argparse
import gzip
import hashlib
import json
import math
from functools import lru_cache
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.special import betaincinv
if __package__:
    from . import risk_reveal as r, risk_angle_review as audit
else:
    import risk_reveal as r, risk_angle_review as audit

SOURCE="47c6ab1957ea9154bcab4a6b4b0cbd109c6fe28e"
PRIMARY="d423d48b1967e96bbfd3e3699e4d7b44660da0d4"
EARLY="ecf3a086d57d42c08eecd54e016e22d7d647bf5c5d384a25bca1b2c724d50842"
ORIGIN="6012923280b4f08a97a206d55501ceb7b5a0eb939e06badcc3042e7519d18131"
KERNEL="9f2c52a9462c5f5453e3c0b6c9bba73eb86c7f4e51a298c18e31f4f26bb51d03"
ORDER=("reveal20_origin","reveal20_verify","reveal21_verify","reveal21_draw")
DEN=10**8
LEVEL=720
Z=r.Z
rt,rr,rw,need,dec=audit.rt,audit.rr,audit.rw,audit.need,audit.decimal


def take(p,entry,name):
    f=p/name
    need(entry["file"]==name and rt.sha(f)==entry["compressed"],"archive hash")
    x=json.loads(gzip.decompress(f.read_bytes()))
    need(entry["n"]==len(x) and rr.digest(x)==entry["payload"],"payload")
    return x


def code(early):
    names=["risk_integer.py","risk_angle.py","risk_rkguard.py","risk_velocity.py",
           "risk_fixed_fft.py","risk_fixed_fft.c","risk_reveal.py"]
    if not early:
        names.append("risk_scalar.py")
    def sha(s):
        raw=Path(__file__).with_name(s).read_bytes().replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")
        return hashlib.sha256(raw).hexdigest()
    x={s:sha(s) for s in names}
    if early:
        x["risk_reveal.py"]=EARLY
    return x


def equivalence(old,new):
    need(old["group"]==new["group"]==0 and old["inputs"]==new["inputs"],"pilot inputs")
    for k in r.LABELS:
        x,y=old["runs"][k],new["runs"][k]
        if k=="S":
            need(x["status"]=="range" and x["last"]==70 and y["status"]=="complete" and
                 all(y["values"][name]==z for name,z in x["values"].items()),"lost original stop")
        else:
            need(x==y and x["status"]=="complete","changed matched arithmetic")


def panel(root):
    p=Path(root)/"reveal"
    doc=json.loads((p/"manifest.json").read_bytes())
    need(doc["source"]==SOURCE and doc["primary"]==PRIMARY and doc["kernel"]==KERNEL and
         doc["old"]==ORIGIN and doc["inputs"]==r.a.SOURCE and doc["field"]==rt.sha(p/"origin.npy"),
         "fixed implementations")
    d=take(p,doc["ledger"],"jobs.json.gz")
    provided=d["ledger"]
    need(set(provided)==set(ORDER) and len(doc["assignments"])==8,"allocation")
    q,traces,_=audit.study(root)
    need(rr.digest(traces[0])==ORIGIN,"history")
    head=traces[0]["trace"][58]
    field=np.load(p/"origin.npy",allow_pickle=False)
    need(field.shape==(2,1,2,64,64) and r.a.emit(58,field,[],[],0)["state"]==head["state"],"origin field")
    r.m.check_state(field)
    rows=[]
    for i,entry in enumerate(doc["assignments"]):
        rows.extend(take(p,entry,f"draw_{i:02d}.json.gz"))
    need(len(rows)==r.GROUPS and [u["group"] for u in rows]==list(range(r.GROUPS)),"missing groups")
    r.check(d["pilot"],head)
    equivalence(d["pilot"],rows[0])
    catalog=[]
    sources=[code(True),code(False)]
    parent=None
    for name in ORDER:
        body=provided[name]
        prior=name.startswith("reveal20")
        rev=SOURCE if prior else PRIMARY
        group=name.split("_")[-1]
        cases=body["jobs"]
        need(body["revision"]==rev and len(cases)==(512 if group=="draw" else 1) and
             any(x.split()[0]=="0" for x in body["exits"].values()),"parent exits")
        for j,job in enumerate(cases):
            meta=job["info"]
            c=meta["config"]
            rw.check_attempt(dict(job,config=c),rev)
            a=job["attempts"][-1]
            need(job["job"]==f"{group}_{j:04d}_{rr.digest(c)[:10]}" and
                 a["pid"]==a["parent_exit"]["pid"] and a["parent_exit"]["code"]==0 and
                 meta["source_code"]==sources[int(not prior)],"job lineage")
            ids=[] if group=="origin" else [0] if group=="verify" else list(range(1+4*j,min(5+4*j,2048)))
            need(c["stage"]==group and c["parent"]==parent and c["indices"]==ids and
                 c["streams"]==[r.seed(i,0) for i in ids] and c["source"]==r.a.SOURCE and c["kernel"]==KERNEL
                 and tuple(c["labels"])==r.LABELS and c["clock"]==[50,58,100] and c["old"]==ORIGIN
                 and c["role"]=="reveal_development" and c["start"]==63 and c["scheme"]=="low" and
                 c["env"]=="jets" and c["backend"]=="cpu","configuration")
            if group=="origin":
                need(meta["head"]==head and meta["results"]=={"state":audit.fingerprint(field)},"head mismatch")
                parent=dict(job=job["job"],revision=rev,attempt=a["attempt"],records=a["records"],
                            summary=a["summary"],config=rr.digest(c))
                block=[]
            else:
                block=[d["pilot"]] if prior else [rows[i] for i in ids]
                raw=np.frombuffer(r.encode(block),dtype=np.uint8)
                need(meta["groups"]==len(block) and meta["receipt"]==rr.digest(block) and
                     meta["results"]=={"trace":audit.fingerprint(raw)},"partial draw")
            catalog.append(dict(job=job["job"],name=name,n=len(block),attempts=len(job["attempts"]),
                                seconds=sum(x["seconds"] for x in job["attempts"]),
                                steps=sum(k["steps"] for z in block for k in z["runs"].values()),
                                stops=sum(k["status"]!="complete" for z in block for k in z["runs"].values()),
                                records=a["records"]))
    for row in rows:
        r.check(row,head)
    return q,rows,catalog


def allowed(k,n,x,den=DEN,level=LEVEL):
    """Is the exact binomial upper tail under x/den at most 1/level?"""
    need(type(k) is int and type(n) is int and 1<=k<=n and type(x) is int and 0<=x<den,"tail")
    y=den-x
    term=math.comb(n,k)*x**k*y**(n-k)
    total=term
    for i in range(k,n):
        term=term*(n-i)*x//((i+1)*y)
        total+=term
    return level*total<=den**n


@lru_cache(None)
def lower(k,n):
    need(0<=k<=n and n>0,"Bernoulli counts")
    if not k:
        return F(0)
    x=int(DEN*betaincinv(k,n-k+1,1/LEVEL))
    need(0<=x<DEN and allowed(k,n,x) and (x==DEN-1 or not allowed(k,n,x+1)),"integer quantile check")
    return F(x,DEN)


def bounds(p,q,n):
    need(p>=0 and q>=0 and p+q<=n,"overlapping certainties")
    return lower(p,n),1-lower(q,n)


def interval(info):
    if info["status"]!="complete":
        return None,None
    x=info["values"]["100"]
    y=x["poly"][0]
    return y-x["error"],y+x["error"]


def category(h):
    l,u=interval(h)
    if l is None:
        return 0
    return int(l>0)-int(u<0)


def counts(rows):
    for row in rows:
        b=category(row["runs"]["fresh"])
        for key in r.LABELS:
            h=row["runs"][key]
            lo,hi=interval(h)
            y=category(h)
            sign=b if key=="fresh" else -y*b
            yield dict(group=row["group"],arm=key,stream=r.seed(row["group"],r.LABELS.index(key)),
                       shared=h["shared"],last=h["last"],status=h["status"],steps=h["steps"],
                       lower=None if lo is None else dec(F(lo,Z)),upper=None if hi is None else dec(F(hi,Z),True),
                       sign=y,pair_event=sign,inputs=row["inputs"])


def risk_table(records):
    n=len(records)//len(r.LABELS)
    need(len(records)==n*len(r.LABELS) and n>0,"denominator")
    out=[]
    raw={}
    for key in r.LABELS:
        block=[q for q in records if q["arm"]==key]
        need([q["group"] for q in block]==list(range(n)),"missing pairs")
        p=sum(z["pair_event"]==1 for z in block)
        q=sum(z["pair_event"]==-1 for z in block)
        low,high=bounds(p,q,n)
        if key=="fresh":
            fn=lambda x:x*(1-x)
            mid=min(max(low,F(1,2)),high)
            L,H=min(fn(low),fn(high)),fn(mid)
        else:
            L,H=low/2,high/2
        raw[key]=L,H
        out.append(dict(arm=key,n=n,event="positive" if key=="fresh" else "disagree",
                        yes=p,no=q,unresolved=n-p-q,stops=sum(z["status"]!="complete" for z in block),
                        cached=sum(z["shared"]==100 for z in block),positive=sum(z["sign"]==1 for z in block),
                        negative=sum(z["sign"]==-1 for z in block),lo=dec(low),hi=dec(high,True),
                        brier_lo=dec(L),brier_hi=dec(H,True),error_lo=dec(L),error_hi=dec(min(F(1,2),2*H),True)))
    return raw,out


def effects(raw):
    targets=[]
    def add(name,plus,minus):
        low=sum(raw[k][0] for k in plus)-sum(raw[k][1] for k in minus)
        high=sum(raw[k][1] for k in plus)-sum(raw[k][0] for k in minus)
        targets.append(dict(effect=name,plus="+".join(plus),minus="+".join(minus),
                            lower=dec(low),upper=dec(high,True),resolved_positive=low>0,
                            resolved_negative=high<0))
    for i,j in zip(r.LABELS[:4],r.LABELS[1:5]):
        add(i+"_to_"+j,[i],[j])
    add("all_dates",["fresh"],["S"])
    add("amplitude",["S"],["SA"])
    add("phases",["S"],["SP"])
    add("joint_A_P",["SA","SP"],["S"])
    add("phase_minus_amplitude",["SA"],["SP"])
    add("x",["SA"],["SAX"])
    add("y",["SA"],["SAY"])
    add("joint_x_y",["SAX","SAY"],["SA"])
    add("y_minus_x",["SAX"],["SAY"])
    return targets


def regret(rows):
    seq=[interval(x["runs"]["fresh"]) for x in rows]
    n=len(seq)
    data=[]
    total=[F(0),F(0)]
    prev=0
    for k in r.LIMITS:
        positive=sum(l is not None and 1000*l>k*Z for l,u in seq)
        negative=sum(u is not None and 1000*u < -k*Z for l,u in seq)
        lo,hi=lower(positive,n),lower(negative,n)
        for i,x in enumerate((lo,hi)):
            total[i]+=x*F(k-prev,1000)
        data.append(dict(milli=k,positive=positive,negative=negative,n=n,plus_rate_lb=dec(lo),
                         minus_rate_lb=dec(hi),pulse_loss_lb=dec(total[0]),zero_loss_lb=dec(total[1]),
                         optimum_lb=dec(min(total))))
        prev=k
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    _,rows,work=panel(args.root)
    checks=list(counts(rows))
    raw,report=risk_table(checks)
    summary=effects(raw)
    loss=regret(rows)
    for key,items in (("draws",checks),("risk",report),("effects",summary),("regret",loss),("work",work)):
        rt.write_table(args.out/f"reveal_{key}.csv",items)
        print(key,len(items))
    for q in report:
        print(q["arm"],q["yes"],q["no"],q["stops"],q["brier_lo"],q["brier_hi"])
    print("regret",loss[-1])


if __name__=="__main__":
    main()
