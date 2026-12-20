"""Second implementation of the eight registered decisions. Read released blocks only."""
from pathlib import Path
import argparse
import gzip
import json
import math
import re

import numpy as np
if __package__:
    from . import risk_tables as rt
    from . import risk_registration as reg
else:
    import risk_tables as rt
    import risk_registration as reg


TESTS=("turb_amplitude","jets_phase","turb_state_and_moves","turb_checked_prediction",
       "jets_checked_prediction","turb_raw_prediction","jets_raw_prediction","turb_pulse")
KNOWN=("base","weaker","phase_hold","amp_hold","phase_slow")
NOVEL=("mix_shift","mix_hidden")
SIMPLE=("constant","sensor_norm","action_norm","ridge")
GROUPS={"core":KNOWN,"unseen":NOVEL}
N=32
SEEDS={"turb":7401221,"jets":7401222}


def load(root):
    evidence=root/"registration"
    reg.verify(evidence,release=True)
    receipt=json.loads((evidence/"release.json").read_bytes())
    rows_file=root/"confirmation"/"blocks.jsonl.gz"
    with gzip.open(rows_file,mode="rt",encoding="utf8") as f:
        rows=[json.loads(line) for line in f]
    rt.require(reg.digest([(row["job"],row["attempts"]) for row in rows])==receipt["proof"]["groups"]["examine"],
               "attempt records not bound to release")
    result=json.loads((root/"confirmation"/"inference.json").read_bytes())
    rt.require(rt.sha(rows_file)==result["input_sha256"],"block archive")
    plan=json.loads((evidence/"examine.json").read_bytes())["jobs"]
    claims=json.loads((evidence/"inputs.json").read_bytes())["claims"]
    bind(rows,plan,claims)
    return rows,result


def bind(rows,plan,claims):
    for i,(r,c) in enumerate(zip(rows,plan,strict=True)):
        code=reg.digest(c)
        rt.require(r["job"]==f"examine_{i:04d}_{code[:10]}" and r["attempts"],"unassigned job")
        q=claims[f"refit_{c['env']}_{c['fit']:02d}"]
        proof=q["proof"]
        rt.require(all(r[a]==c[b] for a,b in (("block","fit"),("env","env"),("refit","refit"),
                   ("condition","variant"),("initial","initial"),("noise","noise"),("n","n"))),"config mismatch")
        rt.require(r["inputs"]==proof["input_id"] and r["fit_id"]==reg.digest(q["weights"]),"input or model")
        if c["stage"]=="labels":
            kind="checked" if c["scheme"]=="low" else c["scheme"]
            arms=[kind]
        elif c["stage"]=="jump":
            kind="jump_"+c["scheme"]
            arms=[]
        else:
            kind="raw" if c["proposal"]=="contrast" and c["arms"]==["raw"] else c["proposal"]
            arms=c["arms"]
        rt.require(kind==r["kind"] and set(r.get("arms",{}))==set(arms),"methods")
        for k in arms:
            rt.require(set(r["arms"][k])=={str(h) for h in rt.ENDS},"report clock")
            for totals in r["arms"][k].values():
                rt.require(totals["n"]==r["n"]==totals["valid"]+totals["invalid"],"missing outcome")
                if totals["invalid"]:
                    rt.require(all(totals[key] is None for key in ("gain","gap","tail","worst","negative")),
                               "invalid member dropped")
        if c["n"]==256 and c["horizon"]==500:
            actual=dict(configuration=code,source=proof,fit=c["refit"],solver=r["solver"],hashes=r["hashes"])
            rt.require(q["expected"][code]==reg.digest(actual),"solver or physical configuration")
        for j,a in enumerate(r["attempts"]):
            if a.get("state"):
                rt.require(a["git"]==reg.REV and a["configuration"]==code and a["job"]==r["job"] and
                           a["attempt"]==f"attempt_{j:03d}","task history")
        last=r["attempts"][-1]
        rt.require(last["state"]=="complete" and last["parent_exit"]["code"]==0 and
                   last["pid"]==last["parent_exit"]["pid"] and "abnormal" not in last,"unsuccessful exit")
        rt.require(re.fullmatch("[a-f0-9]{64}",r["sha"]),"unbound numeric record")


def finite(x):
    return float(x) if x is not None else float("nan")


def blocks(rows):
    data={}
    for q in rows:
        key=q["env"],q["block"],q["kind"],q["condition"]
        rt.require(key not in data and key[1] in range(N),"block assignment")
        data[key]=q
    return data


def compare(data,env,i,kind,values,task,model,loss,conditions):
    """Take the best of four condition-averaged losses inside each fit."""
    def average(method):
        rows=[finite(data[env,i,kind,v][values][task][method][loss]) for v in conditions]
        return float(np.mean(rows))
    all_scores=[average(m) for m in SIMPLE]
    baseline=min(all_scores) if all(map(math.isfinite,all_scores)) else float("nan")
    return baseline,average(model)


def margins(data,j):
    def gain(e,v="base",r="checked",name=None):
        return finite(data[e,j,r,v]["arms"][name or r]["500"]["gain"])
    m=list()
    b,w=gain("turb"),gain("turb","weaker")
    m.append(dict(lift_above_5=w-b-5,positive=w,base_loss=-b))
    b,w=gain("jets"),gain("jets","phase_hold")
    m.append(dict(drop_above_10=b-w-10,base_positive=b,held_loss=-w))
    def plan(name,r="contrast"):
        return gain("turb",r=r,name=name)
    f=plan("fieldjoint_zero_4")
    m.append(dict(field_positive=f,over_C_above_5=f-plan("joint_zero_4")-5,
                  over_S_above_5=f-plan("joint_zero_4","state")-5,
                  over_menu_above_5=f-plan("field_zero_4")-5))
    for kind,target in (("checked","reversal50"),("raw","loss50")):
        for env in ("turb","jets"):
            d={}
            for tag,scope in GROUPS.items():
                base,x=compare(data,env,j,kind,"prefix",target,"projected","brier",scope)
                d[tag+"_brier_above_002"]=base-x-.002
            m.append(d)
    d={}
    for tag,scope in GROUPS.items():
        base,x=compare(data,"turb",j,"checked","pulse","d50","temporal","mae",scope)
        d[tag+"_mae_above_2pct"]=.98*base-x
    m.append(d)
    return dict(zip(TESTS,m,strict=True))


def replicate(seed):
    return np.random.default_rng(seed).integers(0,N,size=(20000,N))


def quantiles(a,draws):
    v=np.asarray(a,float)
    rt.require(v.shape==(N,) and draws.shape==(20000,N),"bootstrap dimensions")
    if not np.isfinite(v).all():
        return np.full(4,np.nan)
    ordered=np.sort(v[draws].mean(1))
    bound=np.interp(np.array([.025,.975])*(len(ordered)-1),np.arange(len(ordered)),ordered)
    return np.array((v.mean(),*bound,v.std(ddof=1)))


def probability(k):
    """The null is 32 equiprobable Bernoulli trials. Count the favorable strings exactly."""
    return sum(math.comb(32,i) for i in range(33-k))/(1<<32)


def lower(events,tail):
    if not events:
        return 0.
    # Recursion on the probability of each possible success count.
    a,b=0.,1.
    for _ in range(57):
        p=(a+b)/2
        mass=np.array([1.])
        for __ in range(N):
            mass=np.convolve(mass,[1.-p,p])
        if mass[events:].sum()<tail:
            a=p
        else:
            b=p
    return (a+b)/2


def endpoints(k,level):
    rt.require(k in range(33) and 0<level<1,"binomial arguments")
    alpha=(1-level)/2
    return (lower(k,alpha),1.-lower(N-k,alpha))


def interval(s,expected,w):
    q=quantiles(s,w)
    actual=[finite(expected[k]) for k in ("mean","lo","hi","sd")]
    np.testing.assert_allclose(q,actual,atol=1.e-11,rtol=1.e-11,equal_nan=True)
    return q


def verify(rows,result):
    samples=blocks(rows)
    draws={env:replicate(seed) for env,seed in SEEDS.items()}
    chunks=[margins(samples,j) for j in range(N)]
    rt.require(result["threshold"]==24 and result["family_alpha"]==.05 and result["draws"]==20000
               and set(result["primary"])==set(TESTS),"inference parameters")
    out=[]
    for i,test in enumerate(TESTS):
        reference=result["primary"][test]
        env=test.split("_")[0]
        w=draws[env]
        values=[r[test] for r in chunks]
        names=list(values[0])
        rt.require(set(names)==set(reference["margins"]),"missing component")
        for key in names:
            vector=[v[key] for v in values]
            gold=reference["margins"][key]
            np.testing.assert_allclose(vector,np.array(gold["blocks"],float),atol=1.e-11,rtol=1.e-11,
                                       equal_nan=True)
            interval(vector,gold,w)
        complete=[all(map(math.isfinite,v.values())) for v in values]
        indicators=[ok and min(v.values())>0 for ok,v in zip(complete,values)]
        k=sum(indicators)
        invalid=complete.count(False)
        p=probability(k)
        corrected=min(1.,8*p)
        reject=corrected<=.05
        rt.require(k==reference["wins"] and reference["blocks"]==N and reference["indicators"]==indicators
                   and invalid==reference["unusable"] and reference["all_finite"]==(invalid==0) and
                   reject==reference["reject"],"different block decisions")
        rate,lo,hi,_=interval(indicators,reference["rate"],w)
        ci=endpoints(k,.95)
        family=endpoints(k,1-.05/8)
        np.testing.assert_allclose([p,corrected,*ci,*family],[reference["p"],reference["adjusted"],
                                   *reference["exact95"],*reference["simultaneous"]],rtol=1.e-12,atol=1.e-13)
        out.append(dict(index=i+1,test=test,k=k,n=N,invalid=invalid,estimate=rate,
                        lo=ci[0],hi=ci[1],family_lo=family[0],family_hi=family[1],
                        boot_lo=lo,boot_hi=hi,p=p,adjusted=corrected,reject=reject))
    return out,chunks


def run(root,out):
    rows,analysis=load(root)
    tests,values=verify(rows,analysis)
    rt.write_table(out/"decisions.csv",tests)
    rt.write_table(out/"margins.csv",(dict(test=t,block=i,component=u,value=x)
                    for i,rec in enumerate(values) for t,q in rec.items() for u,x in q.items()))
    print("verified eight tests and 256 paired decisions")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.root,args.out)
