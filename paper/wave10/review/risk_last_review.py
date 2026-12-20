"""Independent offline accounting for five Turb feedback rules and their terminal certificates."""
import argparse
import gzip
import json
from pathlib import Path
from collections import defaultdict
import hashlib
import numpy as np
if __package__:
    from . import risk_tail_review as old, risk_last_law as law
else:
    import risk_tail_review as old, risk_last_law as law

rt,need,rr,core=old.rt,old.need,old.rr,law.z
Z=core.Z
REV=dict(trial="fd0796a515c9aa2f23894af30975cf8341a22860",field="200ca00ca04ed0c2476235d18dfaaebe62c6dce1")
BINARY="9f2c52a9462c5f5453e3c0b6c9bba73eb86c7f4e51a298c18e31f4f26bb51d03"
POLICY=dict(trial="e34ffcc033e11336c76fc9848c58d8d6b48cb9a5c3a1c534bb0f71e0b3112ca0",
            field="d49ac9b7c7499c2eeae7a897291d597568cea6b3dc5af8a73c9324410570443c")
ARMS=("local","known","hold1","guard1","preview1")
PILOT={(0,1),(0,5),(0,7),(0,9)}
READER="9ffec8597d5a035be620deccac8700b4e27a28f5c7beab809dd4235d8f401d40"


def artifacts(group):
    hashes={"wave10_risk_last.py":POLICY[group],"wave10_risk_tail_feedback.py":READER}
    for stem in ("turb_last","integer","velocity","angle","tailbound","fixed_fft"):
        src=Path(__file__).with_name("risk_"+stem+".py")
        for path in ([src,src.with_suffix(".c")] if stem=="fixed_fft" else [src]):
            raw=path.read_bytes().replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")
            hashes[path.name]=hashlib.sha256(raw).hexdigest()
    return hashes


def inventory(root,pilot=False):
    old_data,_=old.load(root)
    prior=json.loads(gzip.decompress((root/"tail"/"ledger.json.gz").read_bytes()))
    source={(x["info"]["config"]["fit"],x["info"]["config"]["origin"]):x["info"] for g in ("guard","taudit")
            for x in prior[g]["jobs"] if x["info"]["config"]["env"]=="turb" and
            x["info"]["config"]["scheme"]=="low"}
    label="last_pilot" if pilot else "last"
    meta,x=rt.panel(root,label)
    fields=x.pop("fields")
    jobs=json.loads(gzip.decompress((root/label/"receipts.json.gz").read_bytes()))
    version=REV["trial"] if pilot else REV
    need(rr.digest(jobs)==meta["ledger"] and meta["revision"]==version and tuple(meta["arms"])==ARMS,"receipts")
    expected=PILOT if pilot else {(i,j) for i in range(3) for j in range(16)}
    need(set(source)=={(i,j) for i in range(3) for j in range(16)} and len(jobs)==len(expected),"roster")
    need(all(len(a)==len(jobs) for a in x.values()),"histories")
    used=set()
    count=defaultdict(int)
    result={}
    work=[]
    pos=0
    for i,job in enumerate(jobs):
        c,m=job["config"],job["info"]
        f,k=c["fit"],c["origin"]
        sel=(f,k)
        need(sel in expected and sel not in used,"assignment")
        used.add(sel)
        group="trial" if sel in PILOT else "field"
        need(group==c["stage"] and any(t.split()[0]=="0" for t in meta["exits"][group].values()),"closure")
        old.rw.check_attempt(job,REV[group])
        last=job["attempts"][-1]
        need(job["job"]==f"{group}_{count[group]:04d}_{rr.digest(c)[:10]}" and last["parent_exit"]["code"]==0
             and last["pid"]==last["parent_exit"]["pid"],"history receipt")
        count[group]+=1
        b=source[sel]
        config=dict(b["config"],role="last_development",stage=group,original=b["config"]["stage"],
                    kernel=BINARY,precision="C float32, flux complex128, exact bounds Q54 Z144")
        need(c==m["config"]==config and m["solver"]==b["solver"] and m["weights"]==b["weights"] and
             m["source"]==b["source_id"] and m["modules"]==artifacts(group),"source or solver")
        h,baseline,n=old_data["turb","low",f,k]
        y={q:v[i] for q,v in x.items()}
        proofs=m["proofs"]
        rows=fields[pos:pos+len(proofs)]
        pos+=len(proofs)
        hashed=dict(y,field=rows if len(proofs) else np.zeros((1,2,43,22),np.float64))
        need(len(proofs)==len(rows) and rr.digest(proofs)==m["receipt"] and
             {q:old.fingerprint(v) for q,v in hashed.items()}==m["results"],"fields or receipts")
        need(n==40 and y["accepted"].shape==(8,5) and y["threshold"]==baseline["threshold"],"arms")
        for key in ("future","ref"):
            np.testing.assert_array_equal(y[key],baseline[key])
        for q in ("accepted","executed","action","y","actual","immediate","cost","free","offered",
                  "energy","age","bad","latent","physical","hold"):
            np.testing.assert_array_equal(y[q][:,:2],baseline[q][:,[0,2]])
        result[sel]=h,y,rows,proofs
        work.append(dict(fit=f,start=k,job=job["job"],attempts=len(job["attempts"]),records=last["records"],
                         seconds=sum(a["seconds"] for a in job["attempts"]),proofs=len(proofs),
                         forecast_s=sum(a["seconds"] for a in proofs),
                         witness_s=sum(a.get("witness_seconds",0) for a in proofs),
                         guard_s=sum(a["seconds"] for a in proofs if 3 in a["arms"]),**m["check"]))
    need(pos==len(fields) and used==expected,"unmatched histories")
    return result,work


def trimmed(value):
    if isinstance(value,list):
        return [trimmed(x) for x in value]
    if isinstance(value,dict):
        return {k:trimmed(v) for k,v in value.items() if not k.endswith("seconds")}
    return value


def check_model(a,v,hold):
    """Validate the integer margins and repeat the support calculation, without redoing FFTs."""
    if "failed" in a:
        need(a["interval"] is None and not a["series"] and not a["witness"],"failed prefix")
        return
    for r in a["series"]:
        if "failed" in r:
            need("poly" not in r and "eligible" not in r,"partially accepted failure")
            continue
        need(r["scale"]==Z and len(r["bills"])==501-a["t"] and r["periods"]==1
             and 1<=r["prior_error"]<=r["error"] and len(r["radii"])==2 and all(0<=k<Z for k in r["radii"]),
             "stage or horizon")
        need(not any(p for p,t in zip(r["poly"],core.LABELS) if len(t)>2*r["degree"]),"unaligned degree")
        expected=core.narrow(r,v,hold)
        need(all(r[k]==b for k,b in expected.items()),"renewal limits")
    interval=core.intersection(a["series"])
    need(interval==a["interval"],"intersection")
    trials=[]
    if interval is not None and interval[0]<=0<=interval[1]:
        series=[r for r in a["series"] if "poly" in r]
        trials=list(core.choices(series[-1],v))+([[]] if hold else [])
    need([w["trial"] for w in a["witness"]]==trials,"rotations")
    for w in a["witness"]:
        if "failed" not in w:
            need(w["lower"]<=w["upper"] and w["upper"]>=interval[0] and w["lower"]<=interval[1],
                 "witness interval")


def signed(p):
    return 0 if p is None else int(p[0]>0)-int(p[1]<0)


def known_rate(lo,hi,side):
    """Outward decimal value at 12 places for display."""
    if lo is None:
        return None
    num=(lo if side==0 else -hi)*10**12
    n=num//Z
    num=n if side==0 else -n
    return ("-" if num<0 else "")+str(abs(num)//10**12)+"."+str(abs(num)%10**12).zfill(12)


def certificate(sel,y,a,index,results):
    f,k=sel
    i=a["t"]-493
    ids=a["arms"]
    actual=y["actual"][i,ids[0]]
    v=y["future"][i]
    age=int(y["age"][i,0])
    hold=age+7-i<=14
    need(500-a["t"]==max(age,9)-age+1,"not a single uncertain step")
    if np.array_equal(y["future"][-1],v):
        need(hold,"impossible hold")
    else:
        for d,e in zip(v.reshape(2,2),y["future"][-1].reshape(2,2)):
            need(.79999<=np.linalg.norm(e)<=1.30001 and d@e<=-.3*np.linalg.norm(e)*np.linalg.norm(d),
                 "actual drive outside cap")
    need(np.all(y["future"][i:-1]==v),"early departure")
    check_model(a,v,hold)
    base=dict(fit=f,start=k,t=a["t"],id=index,local_path=0 in ids,guard_path=3 in ids,
              pass_now=y["local"][i,ids[0]],age=age,hold_legal=hold)
    v0=a["interval"]
    sign=signed(v0)
    missed=bool(v0 and (actual<v0[0]/Z-1.e-9 or actual>v0[1]/Z+1.e-9))
    wrong=bool(sign and sign*actual<=0)
    witness=set()
    for w in a["witness"]:
        t=w["trial"]
        valid="failed" not in w
        left,right=(w["lower"],w["upper"]) if valid else (None,None)
        if valid:
            witness.add(signed((left,right)))
        results["witness"].append(dict(base,hold=not t,ky=t[0] if t else None,kx=t[1] if t else None,
                                       b=t[2] if t else None,failure=w.get("failed"),
                                       lower=known_rate(left,right,0),upper=known_rate(left,right,1)))
    for r in a["series"]:
        ok="failed" not in r
        lower,upper=r.get("eligible",(None,None))
        pair=(r["lower"],r["upper"]) if ok else None
        results["degrees"].append(dict(base,degree=r["degree"],failure=r.get("failed"),seconds=r["seconds"],
                                       disk=signed(pair),lower=known_rate(lower,upper,0),
                                       upper=known_rate(lower,upper,1),sign=signed(r.get("eligible")),
                                       width=(upper-lower)/Z if ok else None,
                                       error=r.get("error",0)/Z if ok else None))
    if v0 is not None and sign==0:
        values=law.condition(a,v,age)
        report={"denominator":values["denominator"]}
        for q,x in values.items():
            if q!="denominator":
                n=-((-x*10**15)//law.S) if q.endswith("hi") else (x*10**15)//law.S
                report[q]=("-" if n<0 else "")+str(abs(n)//10**15)+"."+str(abs(n)%10**15).zfill(15)
        results["law"].append(dict(base,**report))
    lo,hi=v0 or (None,None)
    event=dict(base,current=y["immediate"][i,ids[0]],D=actual,hold=y["hold"][i,ids[0]],
               lower=known_rate(lo,hi,0),upper=known_rate(lo,hi,1),width=(hi-lo)/Z if v0 else None,
               failed=v0 is None,sign=sign,wrong=wrong,miss=missed,opposite={-1,1}<=witness,
               seconds=a["seconds"],witness_s=a.get("witness_seconds"))
    results["events"].append(event)
    return sign


def selectors(y,proofs):
    """Five choices evaluated on every Local decision, as well as each on its own path."""
    ok=old.local(y["offered"],y["free"],y["bad"])
    np.testing.assert_array_equal(ok,y["local"])
    n=y["unknown"]
    held=ok&(y["hold"]<0)&np.isfinite(y["hold"])
    safe=(n==0)&held
    for a in proofs:
        if signed(a["interval"])==-1:
            i=a["t"]-493
            safe[i,a["arms"]]=ok[i,a["arms"]]
    preview=ok&(n<=1)&(y["actual"]<0)&np.isfinite(y["actual"])
    decisions=np.stack((ok,(n==0)&held,(n<=1)&held,safe,preview))
    np.testing.assert_array_equal(np.stack([decisions[i,:,i] for i in range(5)],1),y["accepted"])
    return decisions[:,:,0]


def decisions(key,h,y,raw,proofs,results):
    f,k=key
    cmd=y["executed"]
    take=y["accepted"]
    np.testing.assert_array_equal(cmd,np.where(take[...,None],y["action"],0.))
    np.testing.assert_allclose(y["cost"],y["energy"]+.01*np.mean(cmd*cmd,axis=2),rtol=1.e-12,atol=1.e-12)
    np.testing.assert_allclose(y["immediate"],y["offered"]-y["free"],rtol=1.e-12,atol=1.e-12)
    need(np.all(np.abs(y["action"])<=.300001),"amplitude")
    visited=set()
    for i in range(8):
        L=8-i
        age=int(y["age"][i,0])
        lengths=[min(L,d-age+1) for d in range(max(age,9),15)]
        unknown=L-min(lengths)
        need(np.all(y["age"][i]==age) and np.all(y["unknown"][i]==unknown),"clock")
        groups=defaultdict(list)
        for col in range(5):
            groups[tuple(take[:i,col])].append(col)
        for group in groups.values():
            one=group[0]
            need(np.all(y["unique"][i,group]==one),"group")
            for col in group[1:]:
                for name in ("y","action","proof","actual","hold","immediate"):
                    np.testing.assert_array_equal(y[name][i,col],y[name][i,one])
            idx=int(y["proof"][i,one])
            if unknown==1 and (0 in group or 3 in group):
                need(0<=idx<len(proofs) and idx not in visited and group==proofs[idx]["arms"]
                     and proofs[idx]["t"]==i+493,"proof ID")
                visited.add(idx)
                certificate(key,y,proofs[idx],idx,results)
            else:
                need(idx==-1,"unregistered decision")
    need(visited==set(range(len(proofs))) and len(raw)==len(proofs),"unmatched certificate")
    active=selectors(y,proofs)
    for i in range(8):
        for j,arm in enumerate(ARMS):
            results["actions"].append(dict(fit=f,start=k,t=i+493,arm=arm,age=y["age"][i,j],
               unknown=y["unknown"][i,j],local=y["local"][i,j],D=y["actual"][i,j],
               proxy_d=y["actual"][i,0],proxy_accept=active[j,i],accepted=take[i,j],
               cost=y["cost"][i,j],fee=.01*np.mean(cmd[i,j]**2),alarm=y["latent"][i,j]|y["physical"][i,j],
               invalid=y["bad"][i,j],proof=y["proof"][i,j],read_ms=y["reader_ms"][i,j],
               held_ms=y["hold_ms"][i,j],preview_ms=y["truth_ms"][i,j]))
    charge=y["cost"]
    origin=y["ref"][:,0]
    selected=np.where(take,y["actual"],0.).sum(0)
    exact=(charge-origin[:,None]).sum(0)
    delta=np.abs(selected-exact)
    ok=np.isfinite(exact)&np.isfinite(selected)
    need(np.all(delta[ok]<1.e-8),"performance difference")
    stop=origin.sum()
    ref=h["zero"][:,k].sum()+y["ref"][:,1].sum()
    paid0=h["cost"][:,k].sum()
    alarm0=np.any(h["latent"][:,k]|h["physical"][:,k])
    bad0=bool(h["bad"][:,k].any() or not np.isfinite(paid0))
    ref_alarm=bool(h["reference"][:,k].any() or (y["ref"][:,1]>y["threshold"]).any())
    stop_bad=not np.isfinite(stop) or stop<=0.
    zero_bad=not np.isfinite(ref) or ref<=0.
    for i,arm in enumerate((*ARMS,"stop")):
        if arm=="stop":
            cost,alarm,bad=stop,np.any(origin>y["threshold"]),stop_bad
            proxy=commands=effort=gap=0.
        else:
            cost=charge[:,i].sum()
            alarm=(y["latent"][:,i]|y["physical"][:,i]).any()
            bad=bool(y["bad"][:,i].any() or not np.isfinite(cost) or not ok[i] or
                     (i in (1,2,3) and not np.isfinite(y["hold"][:,i]).all()))
            commands=np.any(cmd[:,i]!=0,axis=1).sum()
            effort=np.sum(np.mean(cmd[:,i]**2,axis=1))
            proxy=np.where(active[i],y["actual"][:,0],0.).sum()
            gap=delta[i]
        invalid=bad or stop_bad
        full_invalid=bad or bad0 or zero_bad
        excess=cost-stop if not invalid else np.nan
        gain=-100.*excess/stop if not invalid else np.nan
        full=100.*(ref-paid0-cost)/ref if not full_invalid else np.nan
        results["starts"].append(dict(env="turb",grid="low",fit=f,start=k,arm=arm,cost=cost,stop=stop,
              excess=excess,suffix_gain=gain,commands=commands,effort=effort,prefix=paid0,zero=ref,gain=full,
              invalid=invalid,bad=bad,stop_bad=stop_bad,bad0=bad0,zero_bad=zero_bad,full_invalid=full_invalid,
              alarm=alarm,alarm0=alarm0,reference_alarm=ref_alarm,loss=not invalid and excess>0,
              adverse=invalid or excess>0,proxy=proxy,telescope=gap))


def pairs(data):
    table={(x["fit"],x["start"],x["arm"]):x for x in data}
    w=rt.weights(3,137018)
    for a,b in (("guard1","known"),("guard1","hold1"),("guard1","preview1"),("guard1","local"),
                ("hold1","preview1"),("hold1","known"),("preview1","known")):
        for name in ("excess","suffix_gain","gain","commands","effort","proxy"):
            rows=np.array([[table[i,j,a][name]-table[i,j,b][name] for j in range(16)] for i in range(3)])
            fit=rows.mean(axis=1)
            avg,lo,hi=rt.interval(fit,w)
            yield dict(arm=a,other=b,measure=name,difference=avg,lo=lo,hi=hi,fit0=fit[0],fit1=fit[1],fit2=fit[2],
                       larger=(rows>0).sum(),smaller=(rows<0).sum(),equal=(rows==0).sum(),
                       invalid=(~np.isfinite(rows)).sum())


def coverage(data):
    for arm in ("local","guard"):
        for active in (False,True):
            def matching(row):
                return row[arm+"_path"] and (row["pass_now"] or not active)
            common=[x for x in data["events"] if matching(x)]
            for method in (1,2,3,0):
                items=[x for x in data["degrees"] if x["degree"]==method and matching(x)] if method else common
                need(len(items)==len(common) or any(r["failed"] for r in common),"missing order")
                true={(x["fit"],x["start"],x["t"]):x["D"] for x in common}
                width=[(x["width"] if x["width"] is not None else np.inf) for x in items]
                signed_rows=[x for x in items if x["sign"]]
                yield dict(arm=arm,passing=active,degree=method,n=len(common),
                           histories=len({(r["fit"],r["start"]) for r in common}),
                           disk=sum(bool(x["disk"]) for x in items) if method else None,
                           finite=int(np.isfinite(width).sum()),certain=len(signed_rows),
                           negative=sum(x["sign"]<0 for x in items),positive=sum(x["sign"]>0 for x in items),
                           opposite=None if method else sum(x["opposite"] for x in items),
                           actual_costly=sum(x["D"]>0 for x in common),
                           wrong=sum(x["sign"]*true[x["fit"],x["start"],x["t"]]<=0 for x in signed_rows),
                           width=np.median(width) if width else None)


def redo(dataset,selected,op):
    matched=0
    for (f,j),(h,y,fields,proofs) in sorted(dataset.items()):
        for index,a in enumerate(proofs):
            if selected!="all" and (f,j,index)!=tuple(map(int,selected.split("."))):
                continue
            i=a["t"]-493
            field=fields[index,0]+1j*fields[index,1]
            packed=np.zeros((64,33),np.complex128)
            packed[:22,:22]=field[:22]
            packed[-21:,:22]=field[22:]
            q=y["action"][i,a["arms"][0]]
            value=core.inspect(packed,core.a.field(h["jets"]),q,y["future"][i],7-i,
                               int(y["age"][i,0])+7-i<=14,op)
            need(trimmed(value)==trimmed({k:v for k,v in a.items() if k not in ("t","arms")}),
                 "integer replay")
            print("verified",f,j,index,a["t"],a["arms"],flush=True)
            matched+=1
    need(matched>0,"no such proof")


def review(root,out,pilot=False):
    dataset,work=inventory(root,pilot)
    result=defaultdict(list)
    result["work"]=work
    for key,payload in sorted(dataset.items()):
        decisions(key,*payload,result)
    result["methods"]=list(old.method_rows(result["starts"]))
    result["coverage"]=list(coverage(result))
    if not pilot:
        result["pairs"]=list(pairs(result["starts"]))
    for name,rows in result.items():
        if rows:
            rt.write_table(out/(("last_pilot_" if pilot else "last_")+name+".csv"),rows)
            print(name,len(rows))
    need(not any(x["wrong"] or x["miss"] for x in result["events"]),"missed certificate")
    need(not any(x["wrong"] for x in result["coverage"]),"wrong direction")
    return dataset


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--redo",help="all or fit.origin.index")
    p.add_argument("--kernel",type=Path,help="trusted locally compiled integer transform")
    args=p.parse_args()
    data=review(args.root,args.out,args.pilot)
    if args.redo:
        op=core.m.fft
        if args.kernel:
            if __package__:
                from . import risk_fixed_fft as kernel
            else:
                import risk_fixed_fft as kernel
            op=kernel.Transform(args.kernel)
            kernel.parity(op)
        redo(data,args.redo,op)
