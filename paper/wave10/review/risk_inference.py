"""Locked paired inference from released block-level records. No training dependencies."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import numpy as np

N=32
DRAWS=20_000
SEED=7401221
ALPHA=.05
TASKS=("turb","jets")
CORE=("base","weaker","phase_hold","amp_hold","phase_slow")
HELD=("mix_shift","mix_hidden")
CONDITIONS=CORE+HELD
SIMPLE=("constant","sensor_norm","action_norm","ridge")
FAMILY=("turb_amplitude","jets_phase","turb_state_and_moves","turb_checked_prediction",
        "jets_checked_prediction","turb_raw_prediction","jets_raw_prediction","turb_pulse")
SITES=256


def need(x,msg):
    if not x:
        raise ValueError(msg)


def number(x):
    return float(x) if x is not None else np.nan


def clean(v):
    if isinstance(v,dict):
        return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(tuple,list,np.ndarray)):
        return [clean(x) for x in v]
    if isinstance(v,(np.bool_,bool)):
        return bool(v)
    if isinstance(v,(np.integer,int)):
        return int(v)
    if isinstance(v,(np.floating,float)):
        return float(v) if math.isfinite(v) else None
    return v


def sample_weights(n=N,seed=SEED):
    """The same resampled block indices apply to every condition and arm of a task."""
    indices=np.random.default_rng(seed).integers(n,size=(DRAWS,n))
    w=np.zeros((DRAWS,n),dtype=np.int16)
    np.add.at(w,(np.arange(DRAWS)[:,None],indices),1)
    return w.astype(float)/n


def exact(k,n=N,rate=.5):
    return sum(math.comb(n,j)*rate**j*(1-rate)**(n-j) for j in range(k,n+1))


def clopper_pearson(k,n=N,alpha=.05):
    """Two-sided equal-tailed interval; invert both binomial tails without approximation."""
    need(0<=k<=n and 0<alpha<1,"Invalid binomial counts")
    def lower(events):
        if not events:
            return 0.
        lo,hi=0.,1.
        for _ in range(55):
            rate=(lo+hi)/2
            if exact(events,n,rate)<alpha/2:
                lo=rate
            else:
                hi=rate
        return (lo+hi)/2
    return [lower(k),1-lower(n-k)]


def critical(n=N):
    return next(j for j in range(n+1) if exact(j,n)<=ALPHA/len(FAMILY))


def interval(x,w):
    x=np.asarray(x,float)
    need(x.shape==(w.shape[1],),"Unexpected inference unit")
    if not np.isfinite(x).all():
        return dict(mean=None,lo=None,hi=None,sd=None)
    lower,upper=np.quantile(w@x,[.025,.975])
    return dict(mean=x.mean(),lo=lower,hi=upper,sd=x.std(ddof=1))


def primary(quantities,w):
    """Every required margin must be positive on the same block. Missing is a non-win."""
    need(w.shape==(DRAWS,N),"Wrong bootstrap size")
    rows={name:np.asarray(value,float) for name,value in quantities.items()}
    need(rows and all(x.shape==(N,) for x in rows.values()),"Expected complete paired blocks")
    x=np.stack(list(rows.values()))
    ok=np.isfinite(x).all(0)
    wins=ok & (x>0).all(0)
    k=int(wins.sum())
    p=exact(k)
    return clean(dict(wins=k,blocks=N,unusable=int((~ok).sum()),indicators=wins,p=p,
                      adjusted=min(1.,len(FAMILY)*p),reject=k>=critical(),
                      all_finite=ok.all(),rate=interval(wins,w),exact95=clopper_pearson(k),
                      simultaneous=clopper_pearson(k,alpha=ALPHA/len(FAMILY)),
                      margins={name:dict(blocks=a,**interval(a,w)) for name,a in rows.items()}))


def index(rows):
    out={}
    for r in rows:
        key=(r["env"],r["block"],r["kind"],r["condition"])
        need(key not in out and key[0] in TASKS and key[1] in range(N),"Repeated or unknown assignment")
        out[key]=r
    for e in TASKS:
        for j in range(N):
            required={(m,v):SITES for m in ("checked","raw") for v in CONDITIONS}
            required.update({(m,"base"):64 for m in ("contrast","direct","state","fir")})
            required.update({("jump_low","base"):SITES,("jump_fine","base"):16})
            axis="weaker" if e=="turb" else "phase_hold"
            required.update({(m,v):4 for m in ("wide","fine") for v in ("base",axis)})
            block=[out[e,j,m,v] for (m,v),n in required.items()]
            need(len({r["inputs"] for r in block})==1 and len({r["fit_id"] for r in block})==1,
                 "Unpaired physical bank or fitted observer")
            need(all(r["n"]==required[r["kind"],r["condition"]] for r in block),"Changed start count")
    need(len(out)==24*N*len(TASKS),"Wrong number of jobs")
    for k in ("inputs","fit_id"):
        need(len({r[k] for r in rows})==N*len(TASKS),"Shared units across blocks")
    return out


def column(db,e,kind,var,*path):
    def take(x):
        for p in path:
            x=x[p]
        return number(x)
    return np.array([take(db[e,j,kind,var]) for j in range(N)])


def response(db,e,var="base",kind="checked",arm=None,metric="gain"):
    return column(db,e,kind,var,"arms",arm if arm is not None else kind,"500",metric)


def loss_table(db,e,kind,scope,source,task,stat,methods):
    """Equal weight per condition within block, without a survivor filter."""
    return np.stack([np.mean([column(db,e,kind,v,source,task,m,stat)
                              for v in scope],axis=0) for m in methods])


def compare(db,e,kind,source,task,head,scope,stat="brier"):
    values=loss_table(db,e,kind,scope,source,task,stat,(*SIMPLE,head))
    return values[:-1].min(0),values[-1]


def test_family(db):
    a=response(db,"turb","weaker")
    b=response(db,"turb")
    c=response(db,"jets","phase_hold")
    d=response(db,"jets")
    r=lambda name,kind="contrast":response(db,"turb","base",kind,name)
    f=r("fieldjoint_zero_4")
    tests={"turb_amplitude":dict(lift_above_5=a-b-5,positive=a,base_loss=-b),
           "jets_phase":dict(drop_above_10=d-c-10,base_positive=d,held_loss=-c),
           "turb_state_and_moves":dict(field_positive=f,
                over_C_above_5=f-r("joint_zero_4")-5,over_S_above_5=f-r("joint_zero_4","state")-5,
                over_menu_above_5=f-r("field_zero_4")-5)}
    for kind,task in (("checked","reversal50"),("raw","loss50")):
        for e in TASKS:
            q={}
            for tag,conditions in (("core",CORE),("unseen",HELD)):
                simple,estimate=compare(db,e,kind,"prefix",task,"projected",conditions)
                q[tag+"_brier_above_002"]=simple-estimate-.002
            tests[e+"_"+kind+"_prediction"]=q
    q={}
    for tag,conditions in (("core",CORE),("unseen",HELD)):
        simple,estimate=compare(db,"turb","checked","pulse","d50","temporal",conditions,"mae")
        q[tag+"_mae_above_2pct"]=.98*simple-estimate
    tests["turb_pulse"]=q
    need(tuple(tests)==FAMILY,"Changed confirmatory family")
    return tests


def reports(db,weights):
    result={}
    for e in TASKS:
        w=weights[e]
        def put(key,x):
            result[e+"/"+key]=interval(x,w)
        for kind in ("checked","raw"):
            for var in CONDITIONS:
                for metric in ("gain","cost","zero","gap","adverse","invalid","alarm","tail","frequency","effort"):
                    put("/".join((kind,var,metric)),response(db,e,var,kind,metric=metric))
                if var!="base":
                    for metric in ("gain","gap","adverse"):
                        put("/".join((kind,var,"delta",metric)),response(db,e,var,kind,metric=metric)-
                            response(db,e,"base",kind,metric=metric))
            for key,scope in (("core",CORE),("unseen",HELD)):
                task="reversal50" if kind=="checked" else "loss50"
                for stat in ("mae","brier","variance","bias","centered"):
                    values=loss_table(db,e,kind,scope,"prefix",task,stat,
                                      (*SIMPLE,"increments","projected","true_gap"))
                    for j,name in enumerate((*SIMPLE,"increments","projected","true_gap")):
                        put("/".join((kind,key,name,stat)),values[j])
                    for j,name in ((3,"ridge"),(4,"increments")):
                        put("/".join((kind,key,name+"_minus_projected",stat)),values[j]-values[5])
        for scheme in ("low","wide","fine"):
            if scheme!="wide":
                for stat in ("cert_rate","wrong","retained1","retained8","width","invalid","unknown","outside"):
                    put("jump/"+scheme+"/"+stat,column(db,e,"jump_"+scheme,"base","switch",stat))
            for what in ("gain","gap","adverse"):
                axis="weaker" if e=="turb" else "phase_hold"
                v="checked" if scheme=="low" else scheme
                if v=="checked":
                    get=lambda label:column(db,e,v,label,"first_four",what)
                else:
                    get=lambda label:response(db,e,label,v,metric=what)
                put("small/"+scheme+"/"+what,get(axis)-get("base"))
        joint=response(db,e,"base","contrast","joint_zero_4")
        for arm in ("pulse_zero_4","fieldjoint_zero_4","menu_zero_4","menu_riccati_4","menu_value_4"):
            put("planner/"+arm+"_minus_joint",response(db,e,"base","contrast",arm)-joint)
        put("planner/fieldjoint_minus_fieldpulse",response(db,e,"base","contrast","fieldjoint_zero_4")-
            response(db,e,"base","contrast","fieldpulse_zero_4"))
        for arm in ("state","direct","fir"):
            put("control/"+arm,response(db,e,"base",arm,"raw"))
    return clean(result)


def inference(rows):
    db=index(rows)
    weights={e:sample_weights(seed=SEED+i) for i,e in enumerate(TASKS)}
    tests=test_family(db)
    return clean(dict(primary={k:primary(v,weights[k.split("_")[0]]) for k,v in tests.items()},
                      estimates=reports(db,weights),draws=DRAWS,threshold=critical(),family_alpha=ALPHA,
                      power={str(p):exact(critical(),rate=p) for p in (.5,.65,.7,.75,.8,.85,.9)}))


def read_rows(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return [json.loads(r) for r in f]


def write_rows(path,rows):
    payload="".join(json.dumps(clean(row),sort_keys=True,separators=(",",":"),allow_nan=False)+"\n"
                    for row in rows).encode()
    with Path(path).open("xb") as f:
        f.write(gzip.compress(payload,compresslevel=6,mtime=0))


def analyze(path,dest):
    result=inference(read_rows(path))
    result["input_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
    with dest.open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    parser.add_argument("dest",type=Path)
    args=parser.parse_args()
    analyze(args.path,args.dest)
