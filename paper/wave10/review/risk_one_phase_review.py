"""Match cost signs by physical segment, channel, phase and grid, retaining numerical disagreement."""
from collections import defaultdict
from pathlib import Path
import argparse
import hashlib
import numpy as np

if __package__:
    from . import risk_one_phase as op, risk_future_flux_review as fr
else:
    import risk_one_phase as op, risk_future_flux_review as fr

rt=fr.rt
REV="307dcf4a45a4357a60163cd91ccdd20ca402f3fa"


def check_case(data,c,x,meta,base):
    q,change=op.change(data,c["turn"],c["axis"])
    rt.require(change==meta["design"] and hashlib.sha256(q["after"].tobytes()).hexdigest()==meta["sequence"],
               "phase change")
    rt.require(meta["output_ids"]=={k:fr.tensor_id(v) for k,v in x.items()},"trace digest")
    angle=np.array(change["values"])
    # A second support check, in complex coordinates relative to the original incoming force.
    a=c["axis"]
    values=np.array([q["after"][j,c["turn"]-50,a] for j in range(5)],float)
    reference=data["after"][0,c["turn"]-51,a]
    diff=np.angle(np.exp(1j*values)*np.exp(-1j*float(reference)))% (2*np.pi)
    np.testing.assert_allclose(diff/np.pi,angle,atol=2.e-6,rtol=0.)
    rt.require(np.all((angle>.6)&(angle<1.4)) and np.all(np.diff(angle)>0),"incoming support")
    if change["end"]<100:
        outgoing=data["after"][0,change["end"]-50,a]
        leaving=(np.angle(np.exp(1j*float(outgoing))*np.exp(-1j*values))%(2*np.pi))/np.pi
        rt.require(np.all((leaving>.6)&(leaving<1.4)),"exit support")
    d,ok=op.fx.audit(x)
    cut=c["turn"]-49
    np.testing.assert_array_equal(ok,x["valid"])
    np.testing.assert_array_equal(d,x["delta"])
    rt.require(meta["invalid"]==int((~ok[-1]).sum()),"availability")
    # Reference branch 0 of flux_demo uses the original future without any modification.
    ref=base["delta"][:,0]
    original=base["trace"][:,0]
    before=np.broadcast_to(original[:cut,None],x["trace"][:cut].shape)
    np.testing.assert_allclose(x["trace"][:cut],before,rtol=2.e-10,atol=1.e-10,equal_nan=True)
    np.testing.assert_allclose(x["fee"],base["fee"],rtol=1.e-12,atol=1.e-15)
    return d[-1],ok[-1],ref[-1],angle


def effects(values,valid,ref):
    values=np.array(values,float)
    valid=np.array(valid,bool)&np.isfinite(values)
    complete=valid.all()
    available=valid&np.isfinite(ref)
    swapped=available&((values>0)!=(ref>0))
    return dict(invalid=int((~valid).sum()),unverified=int((~available).sum()),reference=ref,
                flips=int(swapped.sum()),positive=int((valid&(values>0)).sum()),
                negative=int((valid&(values<0)).sum()),both=bool((valid&(values<0)).any() and (valid&(values>0)).any()),
                min=values.min() if complete else np.nan,max=values.max() if complete else np.nan,
                span=np.ptp(values) if complete else np.nan)


def stable(x,mask):
    """Require strict signs for the same intervention on all grids and both origins of refinement."""
    ok=np.isfinite(x)&mask
    plus=(ok&(x>0)).all(0)
    minus=(ok&(x<0)).all(0)
    hi=np.where(plus,x.min(0),-np.inf)
    lo=np.where(minus,x.max(0),np.inf)
    return dict(stable_plus=plus.sum(),stable_minus=minus.sum(),
                mixed=np.sum((ok&(x>0)).any(0)&(ok&(x<0)).any(0)),unknown=(~ok).any(0).sum(),
                robust_pair=plus.any() and minus.any(),high_index=int(hi.argmax()) if plus.any() else -1,
                low_index=int(lo.argmin()) if minus.any() else -1,
                smallest_high=hi.max() if plus.any() else np.nan,largest_low=lo.min() if minus.any() else np.nan)


def tables(root):
    m,x=rt.panel(root,"one_phase")
    rt.require(m["revision"]==REV and fr.reg.digest(m["jobs"])==m["receipt"],"source roster")
    plan=op.roster("sweep")+op.roster("resolve")
    rt.require([j["config"] for j in m["jobs"]]==plan,"missing phase job")
    sources={e:op.read(root/"flux_demo"/(e+".npz"),e) for e in rt.ENV}
    original,y,_,_=fr.verify(root,True)
    parts=defaultdict(dict)
    rows=[]
    for j,(c,doc) in enumerate(zip(plan,m["jobs"])):
        fr.work.check_attempt(doc,REV)
        status=doc["attempts"][-1]
        rt.require(status["parent_exit"]["code"]==0 and status["parent_exit"]["pid"]==status["pid"],"exit")
        e,b,t,a=c["env"],c["scheme"],c["turn"],c["axis"]
        index=original[e,0,63][b]
        col=lambda items,k:{key:v[k] for key,v in items.items()}
        d,valid,ref,angle=check_case(sources[e],c,col(x,j),doc["info"],col(y,index))
        applied=doc["info"]["design"]
        key=(e,t,applied["end"],applied["axis"])
        rt.require(b not in parts[key],"repeated grid")
        parts[key][b]=d,valid,angle,doc["info"]["sequence"]
        rows.append(dict(env=e,first=t+1,last=applied["end"],axis=applied["axis"],scheme=b,original_pi=applied["origin"],
                   **effects(d,valid,ref),**{f"pi{k}":v for k,v in enumerate(angle)},
                   **{f"d{k}":r if valid[k] else np.nan for k,r in enumerate(d)}))
    pair_rows=[]
    for (e,t,end,axis),d in sorted(parts.items()):
        rt.require(set(d)==set(op.SCHEMES) and len({q[3] for q in d.values()})==1,"unpaired inputs")
        delta,mask=(np.stack([d[b][k] for b in op.SCHEMES]) for k in (0,1))
        pair_rows.append(dict(env=e,first=t+1,last=end,axis=axis,**stable(delta,mask)))
    rt.require(len(pair_rows)==18 and len(rows)==90,"complete shifts")
    return rows,pair_rows


def run(root,out):
    for name,rows in zip(("one_phase","one_phase_pairs"),tables(root)):
        rt.write_table(out/(name+".csv"),rows)
        print(name,len(rows))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    run(args.root,args.out)
