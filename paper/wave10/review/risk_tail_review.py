"""Offline audit of the last eight decisions. No Torch, no policy models or future feedback required."""
from collections import defaultdict
import argparse
import gzip
import json
import itertools
import math
from pathlib import Path
import numpy as np

if __package__:
    from . import risk_tables as rt, risk_registration as rr, risk_work as rw
    from .risk_scan_review import fingerprint
else:
    import risk_tables as rt, risk_registration as rr, risk_work as rw
    from risk_scan_review import fingerprint


PREFIX = "d0835ad2601a127ab66ee01729133343098ed204"
POLICY = "a1d903370a23e09d5a095e97cea76171ea485510"
RULES = ("local","hold","bound","preview")
SIZES = dict(warm=2,reach=6,drytail=2,taudit=2,guard=118)
MIN, MAX, PAD = .799997,1.300003,2.**-20
need = rt.require


def load(root, pilot=False):
    p = Path(root)
    group = "tail_pilot" if pilot else "tail"
    # Only these archives contain complex spectral states.
    m = json.loads((p/group/"manifest.json").read_bytes())
    src = p/group/"starts.npz"
    need(rt.sha(src)==m["data_sha256"] and m["label"]==group,"file identity")
    with np.load(src,allow_pickle=False) as f:
        z = dict(f)
        need(len(f.files)==len(z) and set(z)==set(m["fields"]),"column list")
    for k,v in z.items():
        need((v.dtype.kind in "biuf" or (k.endswith(("_incoming","_reference_field","_jets")) and
             v.dtype==np.complex128)) and m["fields"][k]==dict(shape=list(v.shape),dtype=str(v.dtype)),
             "field "+k)
    stages = ("warm","drytail") if pilot else tuple(SIZES)
    log = json.loads(gzip.decompress((p/group/"ledger.json.gz").read_bytes()))
    need(m["ledger"]==rr.digest(log) and tuple(m["groups"])==stages and set(log)==set(stages)
         and m["source"]==PREFIX and m["policy"]==POLICY and tuple(m["arms"])==RULES,"family")
    roster = json.loads((p/"factors"/"manifest.json").read_bytes())
    old = {(j["config"]["env"],j["config"]["fit"]): j for j in roster["jobs"] if j["config"]["variant"]=="base"}
    bank,used,work,rows = {}, set(), [], {}
    for name in stages:
        data = log[name]
        first = name in ("warm","reach")
        short = name in ("warm","drytail")
        version = PREFIX if first else POLICY
        need(data["revision"]==version and any(q.split()[0]=="0" for q in data["exits"].values())
             and len(data["jobs"])==SIZES[name],"stage receipts")
        for i,job in enumerate(data["jobs"]):
            meta = job["info"]
            c,a = meta["config"], job["attempts"][-1]
            rw.check_attempt(dict(job,config=c), version)
            need(a["parent_exit"]["code"]==0 and a["parent_exit"]["pid"]==a["pid"] and
                 job["job"]==f"{name}_{i:04d}_{a['configuration'][:10]}", "exit")
            e,k = c["env"],c["fit"]
            expected = old[e,k]
            need(c["stage"]==name and c["role"]=="tail_development" and c["backend"]=="cpu"
                 and c["prefix"]==(20 if short else 492), "clock or role")
            prefix = name+"_"+e+"_"
            x = {s[len(prefix):]: arr[job["index"]] for s,arr in z.items() if s.startswith(prefix)}
            need({n:fingerprint(v) for n,v in x.items()}==meta["results" if first else "hashes"],"content hash")
            need((name,e,job["index"]) not in used,"duplicate ordinal")
            used.add((name,e,job["index"]))
            work.append(dict(job=job["job"],stage=name,env=e,fit=k,origin=c.get("origin"),
                             grid=c["scheme"],prefix=c["prefix"],attempts=len(job["attempts"]),
                             seconds=sum(t["seconds"] for t in job["attempts"]),
                             alarm=meta["check"]["alarm"],invalid=meta["check"]["invalid"],
                             invalid_reference=meta["check"]["invalid_reference"],
                             unknown=meta["check"].get("unknown"),unique=meta["check"].get("unique"),
                             telescope=meta["check"].get("largest_error"),miss=meta["check"].get("miss"),
                             unsafe=meta["check"].get("unsafe")))
            if first:
                q = meta["source"]
                need(c["n"]==(2 if short else 16) and q["subset"]==[0,c["n"],500] and
                     c["bank_n"]==64 and c["bank_horizon"]==500 and q["input_id"]==q["parent_input_id"]
                     and q["input_id"]==expected["inputs"] and meta["weights"]==expected["weights"]
                     and meta["fit"]==expected["fit"] and meta["solver"]==expected["solver"]
                     and q["used_hashes"]["jets"]==fingerprint(x["jets"]),"historical inputs")
                check_prefix(c,x)
                key = name,e,k
                need(key not in bank, "duplicate history")
                bank[key] = x,a
                continue
            parent = "warm" if short else "reach"
            h,head = bank[parent,e,k]
            need(c["source"]==dict(group=parent,job=head["job"],attempt=head["attempt"],revision=PREFIX,
                                   records=head["records"],summary=head["summary"],config=head["configuration"])
                 and meta["weights"]==expected["weights"]["contrast"] and
                 meta["source_id"]==expected["inputs"], "upstream change")
            j = c["origin"]
            grid = c["scheme"]
            need(c["horizon"]==8 and grid in ("fine","low") and 0<=j<len(h["threshold"])
                 and np.array_equal(h["future"][:,j],x["future"]) and h["threshold"][j]==x["threshold"],
                 "history alignment")
            need((name=="guard")!=(j==k==0 and grid=="low"), "pilot counted twice")
            step = (40 if e=="turb" else 10)*(1+(grid=="fine"))
            need(meta["solver"]["substeps"]==step and meta["solver"]["grid"]==(128 if grid=="fine" else 64),
                 "resolution")
            if short==pilot:
                key = e,grid,k,j
                need(key not in rows,"duplicate physical start")
                rows[key] = h,x,step
    assignments = {(e,"low",0,0) for e in rt.ENV} if pilot else {
        (e,g,k,j) for e in rt.ENV for g in ("low","fine") for k in range(3) for j in range(4 if g=="fine" else 16)}
    need(set(rows)==assignments,"incomplete assignments")
    return rows,work


def local(cost,zero,bad):
    return ~bad & ((zero-cost)>1.e-9*np.maximum(1.,np.maximum(zero,cost)))


def check_prefix(c,x):
    a,v,take = x["action"],x["executed"],x["accepted"]
    need(a.shape==v.shape==(c["prefix"],c["n"],8) and np.all(np.abs(a)<.300001),"commands")
    np.testing.assert_array_equal(take,local(x["proposed"],x["initial_free"],x["bad"]))
    np.testing.assert_array_equal(v,np.where(take[...,None],a,0.))
    np.testing.assert_array_equal(x["previous"],v[-1].astype(np.float32))
    np.testing.assert_allclose(x["cost"],x["energy"]+.01*np.mean(v**2,-1),rtol=1.e-11,atol=1.e-12)
    np.testing.assert_allclose(x["cost"],np.where(take,x["proposed"],x["initial_free"]),rtol=1.e-11,atol=1.e-12)
    for name,kind in (("incoming","energy"),("reference_field","zero")):
        w = np.abs(x[name])**2
        np.testing.assert_allclose(w.sum((1,2))-.5*w[:,:,0].sum(1),x[kind][-1],rtol=1.e-11,atol=1.e-11)
    change = np.any(np.diff(x["history"],axis=0)!=0,axis=-1)
    last = np.max(np.arange(1,c["prefix"])[:,None]*change,axis=0)
    np.testing.assert_array_equal(c["prefix"]-last,x["age"])
    need((last>=7).all(),"missing old phase")


def support(M,old,anchor,error):
    """Independent circle extrema in angular coordinates. Include a stationary amplitude."""
    u = old.reshape(2,2)
    phase = np.arctan2(u[:,1],u[:,0])
    arc = np.arccos(.30899)
    g = (M[0,1:]+M[1:,0]).reshape(2,2)
    Q = .5*(M[1:,1:]+M[1:,1:].T)
    delta = np.sum(np.diag(Q))/2.
    low,high = 0.,0.
    for i,v in enumerate(g):
        p = phase[i]+np.pi
        y = np.array([p-arc,p+arc])
        values = (v[0]*np.cos(y)+v[1]*np.sin(y)).tolist()
        for sign in (1.,-1.):
            t = np.arctan2(sign*v[1],sign*v[0])
            if abs(np.angle(np.exp(1j*(t-p))))<=arc+1.e-13:
                values.append(sign*float(np.linalg.norm(v)))
        low += min(values)
        high += max(values)
        a = 2*i
        s = (Q[a,a]+Q[a+1,a+1])/2.
        Q[a,a] -= s
        Q[a+1,a+1] -= s
    qerr = MAX**2*min(2*math.sqrt(float((Q*Q).sum())),float(abs(Q).sum()))
    rad = (error+qerr)*(1+2.**-30)+1.e-100+PAD
    values = []
    for p in (low,high):
        domain = [MIN,MAX]
        if abs(delta)>1.e-18:
            domain.append(np.clip(-p/(2*delta),MIN,MAX))
        values.extend(anchor+M[0,0]+p*r+delta*r*r for r in domain)
    return np.array([min(values)-rad,max(values)+rad])


def cases(x,i,j,age,steps):
    f = x["future"][i:]
    m = len(f)
    choices = sorted({min(m,d-age+1) for d in range(9,15) if d>=age})
    use = x["part_r"][i,j]
    need(list(use[:len(choices)])==choices and not use[len(choices):].any(),"renewal alternatives")
    realized = m
    if (f!=f[0]).any():
        realized = int(np.flatnonzero((f!=f[0]).any(-1))[0])
        need(np.all(f[realized:]==f[realized]),"second renewal")
        a,b = (t.reshape(2,2) for t in (f[0],f[realized]))
        mag = np.linalg.norm(b,axis=1)
        need(np.all((mag>=MIN)&(mag<=MAX)) and np.ptp(mag)<2.e-12 and
             ((a*b).sum(1)<=-.30899*mag*np.linalg.norm(a,axis=1)).all(),"drive support")
    need(realized in choices,"unsupported time")
    row = lambda k:x["part_"+k][i,j]
    y = x["actual"][i,j]
    deltas = np.diff(x["fixed"][i,j,:m],axis=1).ravel()
    fee = .01*np.mean(x["action"][i,j]**2)
    fail = unknown = checks = outside = tightmiss = 0
    err = np.nan
    for k,r in enumerate(choices):
        status = row("status")[k]
        v = row("interval")[k]
        n = m-r
        count = row("substeps")[k]
        need(0<=count<=steps*n and 0<=status<=6,"budget or status")
        if not n:
            need(status==0 and count==0,"deterministic segment")
            np.testing.assert_allclose(v,x["hold"][i,j],atol=2.e-11,rtol=1.e-11)
        elif status>1:
            fail += 1
            need(np.isneginf(v[0]) and np.isposinf(v[1]) and np.isinf(row("residual")[k]),"cap")
        else:
            need(status==1 and count==steps*n and row("residual")[k]>=0,"cutoff")
            A = row("anchor")[k]
            np.testing.assert_allclose(A,fee+deltas[:r].sum()+n*deltas[r-1],rtol=1.e-10,atol=2.e-9)
            M,E = row("matrix")[k],row("residual")[k]
            need(np.sum(abs(M))<512. and E<1.e5 and row("canonical")[k]<1.e-12,"matrix")
            np.testing.assert_allclose(v,support(M,f[0],A,E),rtol=2.e-10,atol=2.e-10)
            if r==realized and np.isfinite(y):
                u = np.r_[1.,f[r]]
                err = abs(A + u@M@u - y)
                tightmiss = int(err>E+PAD)
                checks += 1
        if r==realized:
            unknown = int(not np.isfinite(y))
            outside = int(not unknown and (y<v[0]-1.e-9 or y>v[1]+1.e-9))
    hull = row("interval")[:len(choices)]
    lo,hi = x["limits"][i,j]
    np.testing.assert_array_equal([lo,hi],[hull[:,0].min(),hull[:,1].max()])
    important = m>1 and min(choices)<m
    signed = lo>0 or hi<0
    wrong = signed and not unknown and ((lo>0 and y<=0) or (hi<0 and y>=0))
    return dict(remaining=m,age=age,r_actual=realized,r_min=min(choices),r_max=max(choices),
                possible=important,deterministic=m>1 and not important,terminal=m==1,
                nonzero=bool(np.any(x["action"][i,j]!=0)),local=bool(x["local"][i,j]),
                immediate=x["immediate"][i,j],D=y,hold=x["hold"][i,j],lower=lo,upper=hi,
                width=hi-lo,decided=signed,positive=lo>0,wrong=wrong,miss=outside,
                held_accept=x["hold_take"][i,j],bound_accept=x["bound_take"][i,j],
                preview_accept=x["preview"][i,j],alternatives=len(choices),exhausted=fail,
                unbounded=not np.isfinite([lo,hi]).all(),checked=checks,abs_error=err,
                error_miss=tightmiss,unavailable=unknown,substeps=int(row("substeps").sum()))


def decisions(key,h,x,steps):
    e,g,k,j = key
    tag = dict(env=e,grid=g,fit=k,start=j)
    prefix = len(h["history"])
    fee = .01*np.mean(x["action"]**2,axis=2)
    issued = x["executed"]
    select = x["accepted"]
    w = x["action"]
    valid = ~x["bad"]
    need(w.shape==(8,4,8) and np.abs(w).max()<=.300001 and select.dtype==bool,"command range")
    np.testing.assert_array_equal(issued,np.where(select[...,None],w,0.))
    charge = x["energy"]+.01*np.mean(issued**2,axis=2)
    np.testing.assert_allclose(charge,x["cost"],atol=1.e-12,rtol=1.e-12)
    np.testing.assert_allclose(charge,np.where(select,x["offered"],x["free"]),atol=1.e-12,rtol=1.e-12)
    np.testing.assert_allclose(x["immediate"],x["offered"]-x["free"],atol=1.e-12,rtol=1.e-12)
    local_ok = local(x["offered"],x["free"],x["bad"])
    active = np.stack([local_ok, local_ok&np.isfinite(x["hold"])&(x["hold"]<0),
                       local_ok&x["checked"]&(x["limits"][...,1]<0),
                       local_ok&np.isfinite(x["actual"])&(x["actual"]<0)])
    for i,z in enumerate(("local","hold_take","bound_take","preview")):
        np.testing.assert_array_equal(active[i],x[z])
        np.testing.assert_array_equal(active[i,:,i],select[:,i])
    for name in ("reader_ms","bound_ms","truth_ms","hold_ms"):
        need((np.isfinite(x[name])&(x[name]>=0)).all(),"time")
    before = h["history"][-1,j]
    age = int(h["age"][j])
    rows = []
    for i,f in enumerate(x["future"]):
        m = 8-i
        if np.array_equal(before,f):
            age += 1
        else:
            need(age>=9,"short hold")
            age = 1
        need(1<=age<=14 and (x["age"][i]==age).all(),"duration")
        before = f
        b,t = x["branch"][i],x["fixed"][i]
        for arr,outcome in ((b,"actual"),(t,"hold")):
            need(np.isnan(arr[:,m:]).all(),"wrong endpoint")
            y = (arr[:,:m,1]-arr[:,:m,0]).sum(1)+fee[i]
            np.testing.assert_allclose(y,x[outcome][i],atol=1.e-10,rtol=1.e-10)
            np.testing.assert_allclose(arr[:,0,0],x["free"][i],atol=1.e-10,rtol=1.e-10)
            np.testing.assert_allclose(arr[:,0,1]+fee[i],x["offered"][i],atol=1.e-10,rtol=1.e-10)
        require_start = next((n for n in range(m) if (x["future"][i+n]!=f).any()),m)
        np.testing.assert_allclose(b[:,:require_start],t[:,:require_start],rtol=1.e-11,atol=1.e-11)
        histories = {}
        for d,arm in enumerate(RULES):
            history = tuple(select[:i,d].tolist())
            members = histories.setdefault(history,[])
            members.append(d)
        for group in histories.values():
            u = group[0]
            need(all(x["unique"][i,v]==u for v in group),"prior action grouping")
            for v in group[1:]:
                for name in ("y","action","hold","actual","immediate","age","limits"):
                    np.testing.assert_array_equal(x[name][i,v],x[name][i,u])
        for a in (0,2):
            need(x["checked"][i,a],"missing decision support")
            v = cases(x,i,a,age,steps)
            rows.append(dict(tag,arm=RULES[a],t=prefix+i+1,accepted=select[i,a],**v))
    target = np.where(select,x["actual"],0.).sum(0)
    diff = (charge-x["ref"][:,0,None]).sum(0)
    ok = np.isfinite(diff)&np.isfinite(target)
    error = np.where(ok,abs(diff-target),np.nan)
    outcomes = []
    alarm0 = np.any(h["latent"][:,j]|h["physical"][:,j])
    ref_alarm = np.any(h["reference"][:,j]) or np.any(x["ref"][:,1]>x["threshold"])
    bad0 = bool(h["bad"][:,j].any() or not np.isfinite(h["cost"][:,j]).all())
    paid0 = h["cost"][:,j].sum()
    ref = h["zero"][:,j].sum()+x["ref"][:,1].sum()
    stop = x["ref"][:,0].sum()
    zero_bad = bool(not np.isfinite(ref) or ref<=0.)
    stop_bad = bool(not np.isfinite(stop) or stop<=0.)
    for i,arm in enumerate((*RULES,"stop")):
        if arm=="stop":
            cost,alarm,bad = stop,np.any(x["ref"][:,0]>x["threshold"]),stop_bad
            efforts = commands = 0
            telescope,proxy,actual_gain = 0.,0.,0.
        else:
            cost = charge[:,i].sum()
            alarm = (x["physical"][:,i]|x["latent"][:,i]).any()
            bad = bool((~valid[:,i]|x["forecast_bad"][:,i]).any() or not np.isfinite(cost))
            efforts = np.mean(issued[:,i]**2,axis=1).sum()
            commands = np.any(issued[:,i]!=0.,axis=-1).sum()
            telescope = error[i]
            proxy = np.where(active[i,:,0],x["actual"][:,0],0.).sum()
            actual_gain = target[i]
        invalid_full = bad or bad0 or zero_bad
        invalid = bad or stop_bad
        change = cost-stop if not invalid else np.nan
        gain = -100.*change/stop if not invalid else np.nan
        total_gain = 100.*(ref-paid0-cost)/ref if not invalid_full else np.nan
        outcomes.append(dict(tag,arm=arm,stop=stop,cost=cost,zero=ref,prefix=paid0,excess=change,
                             suffix_gain=gain,gain=total_gain,commands=commands,effort=efforts,
                             bad=bad,stop_bad=stop_bad,bad0=bad0,zero_bad=zero_bad,
                             alarm=alarm,alarm0=alarm0,reference_alarm=ref_alarm,invalid=invalid,
                             full_invalid=invalid_full,loss=not invalid and change>0,
                             adverse=invalid or change>0,proxy=proxy,selected_sum=actual_gain,
                             telescope=telescope))
    need(np.all(np.isfinite(x["threshold"])),"alarm threshold")
    return rows,outcomes


def pair_metrics(items):
    bank = defaultdict(dict)
    for r in items:
        bank[r["env"],r["grid"],r["arm"]][r["fit"],r["start"]] = r
    out = []
    for e,g in itertools.product(rt.ENV,("low","fine")):
        n = 16 if g=="low" else 4
        order = [(i,j) for i in range(3) for j in range(n)]
        weights = rt.weights(3,137018)
        for a,b in (("bound","local"),("bound","hold"),("bound","preview"),("bound","stop"),
                    ("preview","local"),("hold","local"),("local","stop")):
            l,r = bank[e,g,a],bank[e,g,b]
            need(set(l)==set(r)==set(order),"paired sets")
            for measure in ("excess","suffix_gain","gain","commands","effort"):
                z = np.array([l[j][measure]-r[j][measure] for j in order]).reshape(3,n)
                ok = np.isfinite(z)
                avg = z.mean(1)
                effect,lo,hi = rt.interval(avg,weights)
                out.append(dict(env=e,grid=g,left=a,right=b,measure=measure,n=3*n,invalid=int((~ok).sum()),
                                effect=effect,lo=lo,hi=hi,fit0=avg[0],fit1=avg[1],fit2=avg[2],
                                larger=int(((z>0)&ok).sum()),smaller=int(((z<0)&ok).sum()),
                                equal=int(((z==0)&ok).sum())))
    return out


def method_rows(items):
    groups = defaultdict(list)
    for r in items:
        groups[r["env"],r["grid"],r["arm"]].append(r)
    for (e,g,k),group in sorted(groups.items()):
        def x(name):
            return np.array([v[name] for v in group])
        amount = x("suffix_gain")
        full = x("gain")
        yield dict(env=e,grid=g,arm=k,n=len(group),excess=x("excess").mean(),
                   suffix_gain=amount.mean(),suffix_tail=rt.lower_tenth(amount),loss=x("loss").sum(),
                   adverse=x("adverse").sum(),invalid=x("invalid").sum(),alarm=x("alarm").sum(),
                   no_actions=int((x("commands")==0).sum()),frequency=x("commands").mean()/8,
                   effort=x("effort").mean(),rms=np.sqrt(x("effort").mean()/8),
                   full_gain=full.mean(),full_tail=rt.lower_tenth(full),
                   full_loss=int((full<0).sum()),full_invalid=x("full_invalid").sum(),
                   full_alarm=(x("alarm0")|x("alarm")|x("reference_alarm")).sum(),
                   num_invalid=(x("bad")|x("bad0")).sum(),ref_invalid=x("zero_bad").sum(),
                   proxy=x("proxy").mean(),error=np.max(x("telescope")),
                   proxy_wrong=np.sum((x("proxy")>0)!=(x("excess")>0)) if
                   np.isfinite(x("proxy")+x("excess")).all() else None)


def coverage(rows):
    data = defaultdict(list)
    for r in rows:
        p = r["possible"]
        for label,need_it in (("all",True),("possible",p),("fixed",r["deterministic"]),
                              ("terminal",r["terminal"]),("accepted",r["accepted"]),
                              ("local_possible",p and r["local"]),("active_possible",p and r["accepted"]),
                              ("possible_nonzero",p and r["nonzero"])):
            group = data[r["env"],r["grid"],r["arm"],label]
            if need_it:
                group.append(r)
    for (e,g,k,label),group in sorted(data.items()):
        def x(key):
            return np.array([r[key] for r in group])
        def count(key):
            return int(x(key).sum())
        n = len(group)
        costly = np.isfinite(x("D")) & (x("D")>0.)
        yield dict(env=e,grid=g,arm=k,stratum=label,n=n,costly=int(costly.sum()),positive=count("positive"),
                   signed=count("decided"),signed_fraction=count("decided")/n if n else None,
                   wrong=count("wrong"),miss=count("miss"),width=x("width").mean() if n else None,
                   median_width=np.median(x("width")) if n else None,infinite=count("unbounded"),
                   width_infinite=int(bool(count("unbounded"))),unknown=count("unavailable"),
                   envelope_checks=count("checked"),error_miss=count("error_miss"),
                   local_accept=count("local"),held_accept=count("held_accept"),bound_accept=count("bound_accept"),
                   preview_accept=count("preview_accept"),choices=count("alternatives"),exhausted=count("exhausted"),
                   steps=count("substeps"))


def sensitivity(rows,starts,bank):
    key = lambda r:(r["env"],r["arm"],r["fit"],r["start"])
    q = {}
    for row in rows:
        if row["start"]<4:
            q.setdefault(key(row)+(row["t"],),{})[row["grid"]]=row
    matched = {}
    for row in starts:
        if row["start"]<4:
            matched.setdefault(key(row),{})[row["grid"]]=row
    out = []
    for k,x in matched.items():
        a,b = x["low"], x["fine"]
        first_diff = -1
        if k[1]!="stop":
            left,right = [bank[k[0],g,k[2],k[3]][1]["executed"][:,RULES.index(k[1])] for g in ("low","fine")]
            v = np.flatnonzero(np.max(np.abs(left-right),axis=1)>1.e-6)
            if len(v):
                first_diff = 493+int(v[0])
        out.append(dict(env=k[0],arm=k[1],fit=k[2],start=k[3],native=a["excess"],refined=b["excess"],
                        first_diff=first_diff,sign_flip=(a["excess"]>0)!=(b["excess"]>0) if
                        np.isfinite(a["excess"]+b["excess"]) else None,
                        low_actions=a["commands"],fine_actions=b["commands"]))
    detail = []
    for k,x in q.items():
        a,b = x["low"],x["fine"]
        ok = np.isfinite(a["D"]+b["D"])
        detail.append(dict(env=k[0],arm=k[1],fit=k[2],start=k[3],t=k[-1],D_low=a["D"],D_fine=b["D"],
                           low_local=a["local"],fine_local=b["local"],signed_low=a["decided"],
                           signed_fine=b["decided"],sign_flip=(a["D"]>0)!=(b["D"]>0) if ok else None,
                           lower_flip=(a["lower"]>0)!=(b["lower"]>0),upper_flip=(a["upper"]<0)!=(b["upper"]<0)))
    return out,detail


def time_receipt(key,x):
    e,g,k,j = key
    distinct = x["unique"]==np.arange(4)
    sub = x["part_substeps"].sum(-1)
    expense = np.array([16,72,72,72])
    for d,rule in enumerate(RULES):
        yield dict(env=e,grid=g,fit=k,start=j,arm=rule,forward_periods=expense[d],
                   affine_substeps=int(sub[:,d].sum()) if d==2 else 0,
                   probe_substeps=int(sub[:,d].sum()) if d==0 else 0,
                   reader_ms=x["reader_ms"][:,d].sum(),
                   hold_including_first_ms=x["hold_ms"][:,d].sum(),
                   envelope_ms=x["bound_ms"][:,d].sum() if d==2 else None,
                   preview_after_first_ms=x["truth_ms"][:,d].sum(),
                   distinct=int(distinct[:,d].sum()),unique_substeps=int(sub[:,d][distinct[:,d]].sum()))


def review(root,out,pilot=False):
    bank,work = load(root,pilot)
    rows,starts,timing = [],[],[]
    for key,src in sorted(bank.items()):
        measures,ends = decisions(key,*src)
        rows.extend(measures)
        starts.extend(ends)
        timing.extend(time_receipt(key,src[1]))
    base = "tail_pilot_" if pilot else "tail_"
    reports = dict(probes=rows, starts=starts, methods=method_rows(starts),
                   coverage=coverage(rows), work=work, timing=timing)
    if not pilot:
        reports["pairs"] = pair_metrics(starts)
        reports["grids"],reports["grid_actions"] = sensitivity(rows,starts,bank)
    for name,table in reports.items():
        arr = list(table)
        rt.write_table(Path(out)/(base+name+".csv"),arr)
        print(name,len(arr))
    need(not any(q["wrong"] or q["miss"] or q["error_miss"] for q in rows),"stored enclosure counterexample")
    need(not any((q["unsafe"] or (q["telescope"] or 0)>1.e-8 or q["miss"]) for q in work),
         "stored charge or sign counterexample")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    review(a.root,a.out,a.pilot)
