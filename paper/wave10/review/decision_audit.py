"""Read anonymous, offline evidence of costs and adaptive information budgets."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import itertools
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE=Path(__file__).resolve().parent


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def verify(folder):
    """File hashes check agreement with the shipped list, not authorship."""
    found={}
    for line in (folder/"SHA256SUMS").read_text(encoding="ascii").splitlines():
        match=re.fullmatch(r"([a-f0-9]{64})  ([a-zA-Z0-9][a-zA-Z0-9_.-]*)",line)
        require(match is not None,"checksum syntax")
        digest,name=match.groups()
        p=folder/name
        require(name not in found and not p.is_symlink() and p.is_file() and
                sha256(p.read_bytes()).hexdigest()==digest,"content mismatch "+name)
        found[name]=digest
    require(found and {p.name for p in folder.iterdir() if p.suffix in (".py",".json",".npz",".c",".csv")}<=
            set(found),"unchecked source or input")
    return len(found)


def state(z):
    q=np.zeros((64,33),dtype=np.complex128)
    require(z.shape==(43,22) and z.dtype==np.complex128 and np.isfinite(z).all(),"incoming state")
    q[:22,:22]=z[:22]
    q[-21:,:22]=z[22:]
    return q


def arrays(root,stem,n):
    with np.load(root/(stem+".npz"),allow_pickle=False) as data:
        out=dict(data)
    for k in out:
        require(out[k].dtype.kind in "fc" and np.isfinite(out[k]).all(),"unexpected data")
    require(set(out)=={"state","jets","action","current"} and out["action"].shape==(n,8)
            and out["current"].shape==(n,4) and out["jets"].shape==(8,43,22)
            and len(out["state"])==n and np.max(np.abs(out["action"]))<=.300001,"control or array size")
    return out


def terminal(root,out,redo,op):
    import alert
    import bounds as b
    import risk_tables as rt
    core=b.core
    src=json.loads((root/"terminal.json").read_bytes())
    x=arrays(root,"terminal",59)
    require(len(src)==59,"arrival count")
    seq,clocks,prices=[],[],[]
    scores=Counter()
    seen=set()
    for i,row in enumerate(src):
        f,k,age,a=row["fit"],row["start"],row["age"],row["proof"]
        tag=(f,k,row["index"])
        require(tag not in seen and 0<=f<3 and 0<=k<16,"arrival order")
        seen.add(tag)
        v=x["current"][i]
        price=core.a.near(sum(core.a.number(t)**2 for t in x["action"][i])/800,b.Z)
        require(all(r["bills"][0]==price for r in a["series"]),"effort")
        rows,clock,warning=alert.record(f,k,tag[2],v,age,a)
        require(rows and clock and a["interval"] is not None,"missing terminal bound")
        seq.extend(rows)
        clocks.append(clock)
        if warning:
            prices.append(warning)
        for label,j in (("local",0),("guard",3)):
            if j in a["arms"]:
                scores[label]+=1
                for r in a["series"]:
                    l,h=r["eligible"]
                    scores[label+str(r["degree"])]+=int(l>0 or h<0)
        example=f==0 and k==9 and 0 in a["arms"] and a["t"] in (493,494)
        if example:
            require(clock["prior_pass"] and clock["hold"]==1 and clock["renewal"]==(1 if a["t"]==493 else -1),
                    "reported pulse signs")
            scores["examples"]+=1
        if redo=="all" or (redo=="example" and example):
            z=x["state"][i]
            q=core.inspect(state(z[0]+1j*z[1]),core.a.field(x["jets"]),x["action"][i],
                           v,500-a["t"],age+500-a["t"]<=14,op)
            require(b.trimmed(q)=={t:u for t,u in a.items() if t not in ("t","arms")},"integer re-integration")
            print("Replayed arrival",tag,a["t"],flush=True)
    require([scores[k] for k in ("examples","local","local1","local2","local3","guard","guard3")]==
            [2,44,0,36,42,44,43],"clock coverage")
    for name,items in (("history",seq),("clock",clocks),("bit",prices)):
        rt.write_table(out/("last_"+name+".csv"),items)
    warning,=[t for t in prices if t["fit"]==0 and t["start"]==9 and t["t"]==494 and t["local_path"]]
    require(warning["quarter_error"]=="1/6" and F(warning["quarter_lo"])>F(85,100000),"alert value")
    print("Terminal checks",len(clocks),"price at one-quarter noise",
          warning["quarter_lo"],warning["quarter_hi"],"sign error",warning["quarter_error"])


def menu_check(row):
    d=row["values"]
    age=row["age"]
    L=501-row["key"][2]
    dates=sorted({min(L,n-age+1) for n in range(max(age,9),15)})
    require(1<=age<=14 and 3<=L<=8 and d[0]==[dates[0],dates[-1]] and dates[0]<=L-2
            and d[3]==[801,1299] and all(len(q)==2 for q in d) and
            all(type(k) is int and -70<=k<=70 for k in d[1]+d[2]),"rotation or period")
    menu=[]
    labels=[]
    for point in itertools.product((0,1),repeat=4):
        r,y,x,a=[t[j] for t,j in zip(d,point,strict=True)]
        entry=dict(r=r,trial=[] if r==L else [y,x,a])
        if entry not in menu:
            menu.append(entry)
        labels.append(menu.index(entry))
    require(labels==row["labels"] and row["menu"]==menu and len(row["intervals"])==len(menu),"menu")


def show(x,upper):
    q=x*10**12
    n=-((-q)//1) if upper else q//1
    return ("-" if n<0 else "")+str(abs(n)//10**12)+"."+str(abs(n)%10**12).zfill(12)


def trees(root,out,redo,op):
    import game
    import bounds as b
    import risk_tables as rt
    data=json.loads((root/"menus.json").read_bytes())
    x=arrays(root,"menus",143)
    require(len(data)==143,"query count")
    seen=set()
    depth=Counter()
    costs=[]
    count=0
    for i,row in enumerate(data):
        key=tuple(row["key"])
        f,j,t=key
        require(key not in seen and 0<=f<3 and 0<=j<16,"event order")
        seen.add(key)
        menu_check(row)
        intervals=row["intervals"]
        tests,target,lo,hi=game.instance(row,intervals)
        count+=len(intervals)
        if redo=="all" or (redo=="star" and key==(0,14,493)):
            for entry,limits in zip(row["menu"],intervals,strict=True):
                q=b.certify(state(x["state"][i]),b.z.a.field(x["jets"]),x["action"][i],x["current"][i],501-t,entry,op)
                require([q["lower"],q["upper"]]==limits,"menu integration")
            print("Replayed menu",key,len(intervals),flush=True)
        for name in ("adaptive","pre"):
            q=row[name]
            game.table(target,q["weights"])
            require(all(a!=b or w==0 for (a,b),w in zip(row["values"],q["weights"][1:],strict=True)) and
                    len(q["rules"])==5,"irrelevant variable")
        relevant=sum(any((target>>r^target>>(r^(1<<z)))&1 for r in range(16)) for z in range(4))
        depth[relevant]+=1
        for k in range(5):
            entry=dict(fit=f,start=j,t=t,accepted=row["accepted"],k=k,required=relevant)
            for name in ("adaptive","pre"):
                v=game.check(tests,target,lo,hi,k,row[name]["rules"][k],name=="pre")
                require((k<relevant)==(v["mix_lo"]>0)==(v["mix_hi"]>0),"decision depth")
                for z in ("mix_lo","mix_hi","det_lo","det_hi"):
                    entry[name+"_"+z]=show(F(v[z])/b.Z,z.endswith("_hi"))
            costs.append(entry)
    require(count==1620 and len(costs)==715 and sum(r["accepted"] for r in data)==98,"budget")
    rt.write_table(out/"queries.csv",costs)
    print("Menus",len(data),"distinct futures",count,"counts by number of necessary readings",
          [depth[k] for k in range(5)])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--replay",choices=("none","example","star","all"),default="none")
    parser.add_argument("--kernel",type=Path,help="Optional trusted, locally built integer FFT library")
    args=parser.parse_args()
    n=verify(HERE)
    print("Verified",n,"file digests",flush=True)
    sys.path.insert(0,str(HERE))
    import bounds
    args.out.mkdir(exist_ok=False,parents=True)
    op=bounds.core.m.fft
    if args.kernel:
        import risk_fixed_fft
        op=risk_fixed_fft.Transform(args.kernel.resolve())
        risk_fixed_fft.parity(op)
    terminal(HERE,args.out,args.replay,op)
    trees(HERE,args.out,args.replay,op)


if __name__=="__main__":
    main()
