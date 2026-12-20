"""Recompute feedback and one-command evidence for three external simulators from ordered endpoints."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


TASKS = ("cg_burgers","cg_ac","cg_ks")
METHODS = ("contrast","state","direct","fir","adaptive_linear","field")
CLOCKS = ("project","native")
RULES = ("raw",*CLOCKS)
ARMS = (("zero","zero"),*((m,r) for m in METHODS for r in RULES))
CHECKED = [i for i,(_,r) in enumerate(ARMS) if r in CLOCKS]
ENDS = (20,100)
DATES = ("physical","latent","numerical","bad_proposal","bad_free","module")
COMMON = ("project","native","norm2","final","steps","nonzero")
TRIAL = ("project_local","project_min","project_bad","native_local","native_min","native_bad",
         "disagree_early","disagree_end","last_norm2","sum_field_delta","last_field_delta")
TABLES = ("links","blocks","policies","checks","failures","matching")
COUNTS = (2,6912,216,72,57,18)
FILES = ("endpoints.npz",*(x+".csv" for x in TABLES))
DRAWS = 20000
SEED = 20261217


def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def assigned(i):
    return (416701+257*i,1201+2*i,425309+101*i)


def historical():
    for d,n in [(361027,64),*((j,256) for j in (412213,412229,412241)),
                *((assigned(i)[0],256) for i in range(32))]:
        for split,k,length in (("train",0,160),("val",1000,32),("test",2000,n)):
            for r in range(length):
                yield d,split,d*10000+k+r


def links(fingerprint):
    """Both precisions, all separate development, confirmation and fitting inputs, ordered within task."""
    need(fingerprint.shape==(3,2,24128,32) and fingerprint.dtype==np.uint8,"Wrong input inventory")
    past = list(historical())
    need(len(past)==15936,"Wrong historical lengths")
    result = []
    for task,name in enumerate(TASKS):
        for p,precision in enumerate(("f32","f64")):
            keys = [row.tobytes() for row in fingerprint[task,p]]
            old = {k:i for i,k in enumerate(keys[:15936])}
            current = keys[15936:]
            need(len(old)==15936 and len(set(current))==8192,"Within-panel duplicate field")
            for j,key in enumerate(current):
                if key in old:
                    ds,part,seed = past[old[key]]
                    i,r = divmod(j,256)
                    fit,_,bank = assigned(i)
                    result.append(dict(task=name,precision=precision,block=i,fit=fit,
                                       seed=bank*10000+task*3000+2000+r,previous_split=part,
                                       previous_fit=ds,previous_seed=seed+task*3000,
                                       digest=key.hex()))
    expected = [(5,417986,4258148171,"train",416701,4167016022),
                (15,420556,4268248023,"test",421584,4215848053)]
    need([(r["block"],r["fit"],r["seed"],r["previous_split"],r["previous_fit"],r["previous_seed"])
          for r in result]==expected and all(r["task"]=="cg_ks" and r["precision"]=="f32" for r in result),
         "Different historical collisions")
    return result


def check_trace(x,t,j,h,arm):
    """Validate the charged field, effort, terminal boundary, first failure and valid-period denominators."""
    def column(k):
        return x[k][t,:,j,h]
    end = ENDS[h]
    def first(k):
        return x[k][t,:,j]
    def event(k):
        return (first(k)>0)&(first(k)<=end)
    m,rule = arm
    ok = ~event("numerical")
    if m in ("zero","field"):
        need((first("latent")==-1).all(),"Invented monitored output")
    steps,act = (column(k) for k in ("steps","nonzero"))
    expected = np.where(ok,end,first("numerical")-1)
    need(np.array_equal(expected,steps) and (steps>=act).all() and (act>=0).all(),"Invalid count of decisions")
    for k in ("project","native","norm2","final"):
        v = column(k)
        need(np.array_equal(np.isfinite(v),ok) and (v[ok]>=0).all() and np.isnan(v[~ok]).all(),
             "Suppressed or introduced invalid endpoints")
    initial = x["initial"][t]
    norm = column("norm2")
    post = column("project")
    pre = column("native")
    exact = 256*(post-.01*norm/8+initial-column("final"))+norm
    need(np.allclose(pre,exact,atol=2.e-8,rtol=1.e-10,equal_nan=True),"Reward identity or terminal field")
    need((norm[ok]<=act[ok]*8*.600001**2).all() and np.array_equal(norm[ok]>0,act[ok]>0),
         "Effort inconsistent with nonzero count")
    if rule=="zero":
        need(not act.any(),"Nonzero reference")
    if rule not in CLOCKS:
        need((first("bad_free")==-1).all(),"Free branch cannot fail outside a trial")
        return
    for k in ("project_local","native_local","project_min","native_min","last_norm2",
              "sum_field_delta","last_field_delta"):
        v = column(k)
        need(np.array_equal(np.isfinite(v),ok) and np.isnan(v[~ok]).all(),"Missing branch summary")
    diff = column("sum_field_delta")
    last = column("last_field_delta")
    fee = column("last_norm2")
    need((diff[ok]>=last[ok]).all() and (last[ok]>=0).all() and (fee[ok]>=0).all()
         and (fee[ok]<=norm[ok]).all(),"Invalid field or action totals")
    for k,y in (("project",diff-.01*norm/8),("native",256*(diff-last)-norm)):
        value = column(k+"_local")
        minimum = column(k+"_min")
        bad = column(k+"_bad")
        need(np.allclose(value,y,atol=1.e-9,rtol=1.e-10,equal_nan=True)
             and (value[ok]+1.e-9>=end*minimum[ok]).all()
             and np.array_equal(minimum[ok]<0,bad[ok]>0) and ((bad>=0)&(bad<=steps)).all(),
             "Local comparison or truncation error")
    need(not column("project_bad").any(),"Post-charge increase")
    if rule=="native":
        need(np.array_equal(column("native_bad")[ok],(fee[ok]>0).astype(int))
             and np.allclose(column("native_min")[ok],-fee[ok],atol=1.e-11,rtol=0),
             "Wrong last native charge")
        if end==100:
            need(not fee[ok].any() and not last[ok].any(),"Native decision 100 must execute zero")
    early,terminal = column("disagree_early"),column("disagree_end")
    need(((0<=early)&(early<=np.minimum(steps,end-1))).all() and
         ((terminal>=0)&(terminal<=ok.astype(int))).all(),"Invalid choice disagreements")
    if rule=="project" and end==100:
        need(np.array_equal(terminal[ok]>0,fee[ok]>0),"Final selector disagreement")


def validate(x):
    need(set(x)=={"initial","fingerprint",*DATES,*COMMON,*TRIAL},"Wrong array keys")
    initial = x["initial"]
    need(initial.shape==(3,32,256) and initial.dtype==np.float64
         and np.isfinite(initial).all() and (initial>=0).all(),"Wrong initial field energies")
    for k in DATES:
        y = x[k]
        need(y.shape==(3,32,19,256) and y.dtype==np.int16,"Alarm array")
        if k=="module":
            need(np.isin(y,[0,1,2,3,6,7]).all(),"Invalid module")
        else:
            need(((y==-1)|((y>0)&(y<=100))).all(),"Invalid event time")
    need(np.array_equal(x["module"]>0,x["numerical"]>0)
         and np.array_equal(x["module"]==7,(x["bad_free"]>0)|(x["bad_proposal"]>0)),
         "Missing failure cause")
    for k in ("bad_free","bad_proposal"):
        z = x[k]
        need(((z==-1)|((z==x["numerical"])&(x["physical"]>0)&(x["physical"]<=z))).all(),
             "Unreported physical failure")
    for key in COMMON+TRIAL:
        y = x[key]
        integer = key in ("steps","nonzero","project_bad","native_bad","disagree_early","disagree_end")
        need(y.shape==(3,32,19,2,256) and y.dtype==(np.int16 if integer else np.float64),
             "Outcome shape or type")
        if key in TRIAL:
            other = y[:,:,[i for i in range(19) if i not in CHECKED]]
            need((other==-1).all() if integer else np.isnan(other).all(),"Unexpected local comparisons")
    for t in range(3):
        for j,arm in enumerate(ARMS):
            for h in range(2):
                check_trace(x,t,j,h,arm)
    return links(x["fingerprint"])


def mean(rows):
    return np.asarray(rows,float).mean(axis=1)


def usable(a,b):
    return np.isfinite(a)&np.isfinite(b)&(b>0)


def percentage(a,b):
    out = np.full(a.shape,np.nan)
    np.divide(100*a,b,out=out,where=usable(a,b))
    return out


def tenth(values):
    """Equal weight for each block. Do not let the last order statistic receive a whole unit."""
    x = np.sort(values,axis=1)
    q = x.shape[1]/10
    i = int(q)
    total = x[:,:i].sum(1)+(q-i)*x[:,i]
    return np.where(np.isfinite(values).all(1),total/q,np.nan)


def per_block(x,t,j,h,clock):
    """All failed starts stay in the denominator for adverse outcomes and paired wins."""
    m,r = ARMS[j]
    raw = j-RULES.index(r)
    n = ENDS[h]
    def col(k,arm=j):
        return x[k][t,:,arm,h]
    def alarm(k,arm=j):
        y = x[k][t,:,arm]
        return (y>0)&(y<=n)
    def fail(arm):
        return alarm("latent",arm)|alarm("numerical",arm)|alarm("physical",arm)
    zero,baseline,current = [col(clock,a) for a in (0,raw,j)]
    base_gain = percentage(zero-baseline,zero)
    gain = percentage(zero-current,zero)
    invalid = ~np.isfinite(gain)
    failed = invalid|fail(0)|fail(j)
    diff = baseline-current
    gain_diff = percentage(diff,zero)
    losses = gain<0
    trial = r in CLOCKS
    sums = lambda a:a.sum(1).astype(int)
    values = dict(untreated=mean(zero),cost=mean(current),gain=mean(gain),minimum=gain.min(1),
                  lower_tenth=tenth(gain),cost_saving_over_raw=mean(diff),gain_over_raw=mean(gain_diff),
                  lower_tenth_change=tenth(gain)-tenth(base_gain),paired_lower_tenth=tenth(gain_diff),
                  adverse=mean(invalid|losses),failure=mean(failed),physical_rate=mean(alarm("physical")),
                  monitored_rate=mean(alarm("latent")),numerical_rate=mean(alarm("numerical")),
                  win_over_raw=mean(gain_diff>0),negative_count=sums(losses),invalid=sums(invalid),
                  invalid_reference=sums(~np.isfinite(zero)|(zero<=0)),invalid_cost=sums(~np.isfinite(current)),
                  failed=sums(failed),raw_pair_invalid=sums(~np.isfinite(gain_diff)),
                  nonzero=col("nonzero").sum(1),periods=col("steps").sum(1))
    if r=="raw":
        for name in ("cost_saving_over_raw","gain_over_raw","lower_tenth_change",
                     "paired_lower_tenth","win_over_raw","raw_pair_invalid"):
            values[name] = None
    diagnostic = None
    if trial and clock==r:
        local = col(clock+"_local")
        checks = col(clock+"_bad")==0
        valid = np.isfinite(local)&~invalid
        positive = (local>0)&valid
        reversal = positive&checks&losses
        clean = reversal&~failed
        pct = percentage(local,zero)
        early = col("disagree_early").sum(1)
        last = col("disagree_end").sum(1)
        terminal = col("steps")==n
        early_periods = np.minimum(col("steps"),n-1).sum(1)
        diagnostic = dict(positive=sums(positive),checked=sums(checks&valid),reversals=sums(reversal),
                          clean_reversals=sums(clean),reversal_rate=mean(reversal),clean_rate=mean(clean),
                          majority=(sums(reversal)>128).astype(int),clean_majority=(sums(clean)>128).astype(int),
                          local=mean(pct),history=mean(gain-pct),disagree_before_end=early,disagree_at_end=last,
                          before_end=early_periods,at_end=sums(terminal),
                          violations=col(clock+"_bad").sum(1),nonzero_final=sums(col("last_norm2")>0))
    return values,diagnostic


def weights():
    sample = np.random.default_rng(SEED).integers(32,size=(DRAWS,32))
    out = np.zeros((DRAWS,32),dtype=np.float64)
    np.add.at(out,(np.arange(DRAWS)[:,None],sample),1.)
    return out/32


def estimates(columns,draws):
    """Use the same ordered resamples for every task, measure, controller, clock and horizon."""
    names = list(columns)
    report = {}
    valid = [k for k in names if columns[k] is not None and np.isfinite(columns[k]).all()]
    if valid:
        matrix = np.column_stack([columns[k] for k in valid])
        boot = np.einsum("ij,jk->ik",draws,matrix,optimize=False)
        lo,hi = np.quantile(boot,[.025,.975],axis=0)
        avg = matrix.mean(0)
        vals = dict(zip(valid,zip(avg,lo,hi,strict=True),strict=True))
    else:
        vals = {}
    for k in names:
        report[k],report[k+"_lo"],report[k+"_hi"] = vals.get(k,(None,None,None))
    return report


def summarize(values,draws):
    keys = ("untreated","cost","gain","minimum","lower_tenth","cost_saving_over_raw","gain_over_raw",
            "lower_tenth_change","paired_lower_tenth","adverse","failure","physical_rate","monitored_rate",
            "numerical_rate","win_over_raw")
    result = estimates({k:values[k] for k in keys},draws)
    for k,v in values.items():
        if k not in keys:
            result[k] = None if v is None else int(v.sum())
    result["action_frequency"] = result["nonzero"]/result["periods"] if result["periods"] else None
    return result


def diagnostics(values,draws):
    keys = ("local","history","reversal_rate","clean_rate")
    result = estimates({k:values[k] for k in keys},draws)
    for k,v in values.items():
        if k not in keys:
            result[k] = int(v.sum())
    return result


def failures(x,t,j):
    q = dict(task=TASKS[t],proposal=ARMS[j][0],rule=ARMS[j][1],starts=8192)
    for k in DATES[:-1]:
        y = x[k][t,:,j]
        times = y[y>0]
        q[k] = int(len(times))
        q[k+"_first"] = None if not len(times) else int(times.min())
        q[k+"_median"] = None if not len(times) else float(np.median(times))
    for i in (1,2,3,6,7):
        q["module_"+str(i)] = int((x["module"][t,:,j]==i).sum())
    return q


def rescore(x,t,m,p,n):
    """Post hoc sign changes. Retain the original local checks only on their own scored paths."""
    h = ENDS.index(100)
    def col(k,j):
        return x[k][t,:,j,h]
    def gap(rule,objective):
        j = ARMS.index((m,rule))
        factor = 256 if objective=="native" else 1
        return (col(objective,j)-col(objective,0))/factor
    def price(rule):
        return (1/256-.01/8)*col("norm2",ARMS.index((m,rule)))
    # In common field units, the native clock drops the terminal field and
    # raises the price of effort. Build hybrids without subtracting final fields.
    pp,pn = (gap("project",r) for r in CLOCKS)
    np_,nn = (gap("native",r) for r in CLOCKS)
    p_fee,p_clock = pp+price("project"),pn-price("project")
    n_fee,n_clock = nn-price("native"),np_+price("native")
    gaps = np.stack((pp,p_fee,p_clock,pn,np_,n_clock,n_fee,nn))
    zp,zn = col("project",0),col("native",0)/256
    ok = usable(pp,zp)&usable(nn,zn)&np.isfinite(gaps).all(0)
    out = dict(score_incomplete=int((~ok).sum()))
    for label,base,target in (
        ("p_fee",pp,p_fee),("p_clock",pp,p_clock),("p_rescore",pp,pn),("p_path",pp,np_),
        ("n_fee",nn,n_fee),("n_clock",nn,n_clock),("n_rescore",nn,np_),("n_path",nn,pn)):
        out[label+"_new"] = int((ok&(base<=0)&(target>0)).sum())
        out[label+"_removed"] = int((ok&(base>0)&(target<=0)).sum())
    out["both_all_scores"] = int((ok&p&n&(gaps>0).all(0)).sum())
    for bp in (10,100,500,1000):
        hit_p = p&(percentage(pp,zp)>bp/100)
        hit_n = n&(percentage(nn,zn)>bp/100)
        for label,event in (("project",hit_p),("native",hit_n),("both",hit_p&hit_n)):
            out[f"{label}_over_{bp}bp"] = int(event.sum())
    return out


def matched(x,t,m,checked,overlaps,draws):
    """Post hoc H100 intersection by the assigned block and start, without selecting successful pairs."""
    task = TASKS[t]
    h = ENDS.index(100)
    events = []
    for r in CLOCKS:
        j = ARMS.index((m,r))
        z,a = x[r][t,:,0,h],x[r][t,:,j,h]
        local = x[r+"_local"][t,:,j,h]
        event = (percentage(z-a,z)<0)&np.isfinite(local)&(local>0)&(x[r+"_bad"][t,:,j,h]==0)
        row, = (v for v in checked if v["task"]==task and v["proposal"]==m and
                v["rule"]==r and v["horizon"]==100)
        need(int(event.sum())==row["reversals"] and int((event.sum(1)>128).sum())==row["majority"],
             "Inconsistent matched margin")
        events.append(event)
    p,n = events
    both = p&n
    linked = np.zeros_like(both)
    for row in overlaps:
        if row["task"]==task:
            b = row["block"]
            i = row["seed"]-assigned(b)[2]*10000-3000*t-2000
            need(0<=i<256 and not linked[b,i],"Unexpected linked position")
            linked[b,i] = True
    return dict(task=task,proposal=m,horizon=100,starts=p.size,both=int(both.sum()),
                project_only=int((p&~n).sum()),native_only=int((n&~p).sum()),neither=int((~(p|n)).sum()),
                both_majority=int((both.sum(1)>128).sum()),
                separate_majorities=int(((p.sum(1)>128)&(n.sum(1)>128)).sum()),
                linked=int(linked.sum()),linked_both=int((linked&both).sum()),
                **estimates({"both_rate":mean(both)},draws),**rescore(x,t,m,p,n))


def evaluate(x):
    todo = dict(links=validate(x),blocks=[],policies=[],checks=[],failures=[])
    draws = weights()
    for t,task in enumerate(TASKS):
        for j,(m,r) in enumerate(ARMS):
            todo["failures"].append(failures(x,t,j))
            if j==0:
                continue
            for h,end in enumerate(ENDS):
                for clock in CLOCKS:
                    spec = dict(task=task,proposal=m,rule=r,horizon=end,objective=clock)
                    v,d = per_block(x,t,j,h,clock)
                    row = dict(**spec,starts=8192,**summarize(v,draws))
                    todo["policies"].append(row)
                    if d is not None:
                        q = dict(**spec,starts=8192,**diagnostics(d,draws))
                        if row["gain"] is not None:
                            need(math.isclose(row["gain"],q["local"]+q["history"],abs_tol=1.e-8,rel_tol=1.e-10),
                                 "History decomposition")
                        if end==100:
                            need(not q["violations"],"Checked command increased its own local charge")
                        todo["checks"].append(q)
                        diagnostic_keys = tuple(d)
                    for i in range(32):
                        ds,seed,bank = assigned(i)
                        one = dict(**spec,block=i,dataset=ds,training_label=seed,bank=bank,starts=256)
                        one.update({k:None if a is None or not np.isfinite(a[i]) else a[i] for k,a in v.items()})
                        if d is not None:
                            one.update({k:None if not np.isfinite(a[i]) else a[i] for k,a in d.items()})
                        todo["blocks"].append(one)
    todo["matching"] = [matched(x,t,m,todo["checks"],todo["links"],draws)
                        for t in range(len(TASKS)) for m in METHODS]
    for row in todo["blocks"]:
        for k in diagnostic_keys:
            row.setdefault(k,None)
    need([len(todo[k]) for k in TABLES]==list(COUNTS),"Missing assigned combinations")
    return todo


def write(out,tables):
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in tables.items():
        def scalar(value):
            if value is None:
                return ""
            if isinstance(value,(float,np.floating)):
                need(np.isfinite(value),"Undeclared missing value")
                return format(value,".12g")
            return value
        with (out/(name+".csv")).open("w",encoding="utf8",newline="") as f:
            csvout = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            csvout.writeheader()
            for r in rows:
                need(r.keys()==rows[0].keys(),"Inconsistent columns")
                csvout.writerow({k:scalar(v) for k,v in r.items()})


def compare(folder,check):
    for name,n in zip(TABLES,COUNTS,strict=True):
        with (folder/(name+".csv")).open(encoding="utf8",newline="") as f, \
                (check/(name+".csv")).open(encoding="utf8",newline="") as g:
            count = 0
            for i,(row,other) in enumerate(zip(csv.reader(f),csv.reader(g),strict=True)):
                for a,b in zip(row,other,strict=True):
                    if a!=b:
                        need(i and a and b and not (a.lstrip("-").isdigit() or b.lstrip("-").isdigit())
                             and math.isclose(float(a),float(b),abs_tol=1.e-10,rel_tol=1.e-9),
                             "Modified "+name+" row "+str(i))
                count += 1
            need(count==n+1,"Missing "+name)


def run(folder,out):
    info = json.loads((folder/"inventory.json").read_bytes())
    need(info==dict(format=1,draws=DRAWS,seed=SEED,
                    sha256={k:hashlib.sha256((folder/k).read_bytes()).hexdigest() for k in FILES}),
         "Damaged inventory")
    need(out.resolve()!=folder.resolve(),"Use a separate output directory")
    with np.load(folder/"endpoints.npz",allow_pickle=False) as z:
        need(len(set(z.files))==len(z.files),"Repeated keys")
        data = evaluate(dict(z))
    write(out,data)
    compare(folder,out)
    return dict(tasks=3,blocks=96,assignments=576,starts=24576,links=2,
                policies=len(data["policies"]),checks=len(data["checks"]))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(run(Path(__file__).resolve().parent,args.out)))
