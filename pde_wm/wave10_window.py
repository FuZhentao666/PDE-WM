"""Account for the two-period pulse comparisons on the recorded margin branches.

Read-only postprocessing. Each state cost is the field energy on that path.
The free alternatives share drives, even for a comparison at the next period.
"""
from __future__ import annotations

import numpy as np

from pde_wm import wave10_margin as panel
from pde_wm.wave10_galerkin import require

ARMS=tuple(panel.ARMS[i] for i in panel.FULL)
SMALLER=("worse_one","worse_next","worse_two")
FIELDS=("next","two","drop","min_one","min_next","min_two",*SMALLER,
        "first_gap","second_gap","shift","sum_abs","max_abs","residual","roundoff")


def usable(row,zero,h):
    """A bad continuation at h does not affect comparisons ending at h.

    If the action depended on it, its numerical alarm at h still invalidates the score.
    """
    def through(r,k,n):
        t=np.asarray(r[k])
        return (t<0)|(t>n)
    z=np.array(zero["by_horizon"][str(h)]["cost"],float)
    c=np.array(row["by_horizon"][str(h)]["cost"],float)
    return (through(zero,"numerical",h)&through(row,"numerical",h)&through(row,"next_bad",h-1)
            &np.isfinite(c)&np.isfinite(z)&(z>0))


def compare(z,free,paid,next0,next1):
    """All inputs are start by time. The next-period arrays have one fewer column."""
    require(z.shape==free.shape==paid.shape and z.ndim==2 and z.shape[1]>1 and
            next0.shape==z[:,1:].shape==next1.shape,"Incorrect pulse lengths")
    # Evaluate the exact two-period comparison in the same addition order as the selector.
    current=free-paid
    extra=next0-next1
    score=np.concatenate([(free[:,:-1]+next0)-(paid[:,:-1]+next1),current[:,-1:]],axis=1)
    drop=(z[:,2:]-next0[:,1:]).sum(1)
    gaps=np.column_stack([z[:,0]-free[:,0],z[:,1]-next0[:,0],next1-free[:,1:]])
    two=score.sum(1)
    residual=z.cumsum(1)[:,-1]-paid.cumsum(1)[:,-1]-two-drop
    return dict(next=extra.sum(1),two=two,drop=drop,
                min_one=current.min(1),min_next=extra.min(1),min_two=score.min(1),
                worse_one=(current<0).sum(1),worse_next=(extra<0).sum(1),worse_two=(score<0).sum(1),
                first_gap=gaps[:,0],second_gap=gaps[:,1],shift=gaps[:,2:].sum(1),
                sum_abs=np.abs(gaps).sum(1),max_abs=np.abs(gaps).max(1),residual=residual,
                roundoff=residual-gaps.sum(1))


def derive(trace,metrics,ends=panel.ENDS):
    """Operate on the actual selected indices after independent simulation replay."""
    zero=trace["zero"].numpy()
    rows=metrics["rows"]
    out={}
    for j,i in enumerate(panel.FULL):
        name=panel.ARMS[i]
        arm=out[name]={}
        row=rows[name]
        choice=trace["choice"][i].numpy()[...,None]
        energy=trace["energy"][i].numpy()
        tail=trace["tail"][j].numpy()
        def take(v):
            return np.take_along_axis(v,choice,axis=2)[...,0]
        fee=.01*np.square(trace["executed"][i].numpy()).mean(2)
        paid=take(energy)+fee
        future=take(tail)
        free=energy[...,0]
        require(not np.any(tail[:,-1]),"Unexpected continuation beyond terminal time")
        for h in ends:
            valid=usable(row,rows["zero"],h)
            values=compare(zero[:,:h],free[:,:h],paid[:,:h],tail[:,:h-1,0],future[:,:h-1])
            require(all(np.isfinite(v[valid]).all() for v in values.values()),"Unreported invalid comparison")
            arm[str(h)]={k:[x if ok else None for x,ok in zip(v.tolist(),valid,strict=True)]
                         for k,v in values.items()}
    validate(out,metrics,ends)
    return out


def validate(windows,metrics,ends=panel.ENDS):
    rows=metrics["rows"]
    z=rows["zero"]
    require(set(windows)==set(ARMS),"Missing pulse branch")
    for name,block in windows.items():
        row=rows[name]
        require(set(block)==set(map(str,ends)),"Missing pulse prefix")
        for h in ends:
            good=usable(row,z,h)
            ix=str(h)
            base=row["by_horizon"][ix]
            data=block[ix]
            require(set(data)==set(FIELDS) and all(len(v)==len(good) for v in data.values()),
                    "Missing pulse column or start")
            require(all(all((x is None)==(not ok) for x,ok in zip(v,good,strict=True)) for v in data.values()),
                    "Missing pulse scores must be explicit")
            val=lambda x:np.asarray(x,float)[good]
            v={k:val(data[k]) for k in FIELDS}
            require(all(np.isfinite(k).all() for k in v.values()),"Nonfinite pulse entry")
            for key in SMALLER:
                limit=h-1 if key=="worse_next" else h
                n=v[key]
                require(all(x is None or type(x) is int for x in data[key]) and ((0<=n)&(n<=limit)).all()
                        and np.array_equal(n>0,v[key.replace("worse","min")]<0),"Wrong violation count")
            require(not np.any(v["worse_one"]) and
                    (not name.endswith("_continuation") or not np.any(v["worse_two"])),
                    "Executed action lost to a feasible zero")
            c=val(base["cost"])
            ref=val(z["by_horizon"][ix]["cost"])
            single=val(base["instant"])
            scale=np.maximum.reduce([np.ones_like(c),c,ref,single,np.abs(v["next"]),np.abs(v["drop"])])
            # Scale errors by the actual summands, never by the tiny difference of two costs.
            tol=2.e-11*scale
            close=lambda x,y:np.all(np.abs(x-y)<=tol)
            require(close(v["two"],single+v["next"]) and
                    close(ref-c,v["two"]+v["drop"]+v["residual"]) and
                    close(v["residual"],v["first_gap"]+v["second_gap"]+v["shift"]+v["roundoff"]) and
                    close(v["roundoff"],0.) and (h!=2 or not np.any(v["drop"])),
                    "Pulse sum or residual does not close")
            require(np.all((v["max_abs"]>=0)&(v["sum_abs"]>=v["max_abs"])&
                           (v["sum_abs"]<=(h+1)*v["max_abs"]+tol)&
                           (np.abs(v["first_gap"])<=v["max_abs"])&(np.abs(v["second_gap"])<=v["max_abs"])&
                           (np.abs(v["shift"])+np.abs(v["first_gap"])+np.abs(v["second_gap"])<=v["sum_abs"]+tol)),
                    "Inconsistent discrepancy budget")
            for total,m,length in ((single,"min_one",h),(v["two"],"min_two",h),(v["next"],"min_next",h-1)):
                require(np.all(total+tol>=length*v[m]),"Pulse minimum exceeds mean")
