"""Physical-space cross-check at all shifted centers of the continuous development panel."""
from pathlib import Path
import argparse
import numpy as np
if __package__:
    from . import risk_arc_review as a, risk_renew_grid as g
else:
    import risk_arc_review as a, risk_renew_grid as g


def check(key,old,data):
    _,_,_,_,field,jets,u,v,_=old
    L=501-key[2]
    paths=[]
    refs=[]
    for (y,x),d in sorted(data.items()):
        coord=np.array(a.patch.center(v,y,x),float)
        for i,r in zip((2,1),d["rows"],strict=True):
            a.need("failed" not in r and i==r["length"],"failed disk")
            paths.append([v]*(L-i)+[coord]*i)
            refs.append((y,x,i,r["poly"][0],r["error"]))
    # Continued forcing has no angle. Only the first patch stores it.
    h=data[0,0]["hold"]
    a.need(h is not None and all(q["hold"] is None for k,q in data.items() if k!=(0,0)),
           "duplicate constant branch")
    paths.append([v]*L)
    refs.append((-1,-1,0,sum(h["bills"]),h["error"]))
    charges=g.simulate(field,jets,u,np.stack(paths),g.other.SPECS["low"])
    rows=[]
    for (y,x,length,q,e),bill in zip(refs,charges,strict=True):
        gap=abs(q/a.Z-bill)
        a.need(gap<=e/a.Z,"price mismatch")
        rows.append(dict(fit=key[0],start=key[1],t=key[2],y=y,x=x,length=length,
                         price=q/a.Z,error=e/a.Z,advective=bill,gap=gap))
    return rows


def run(root,out):
    payload,_=a.inventory(root)
    rows=[]
    for k,(old,data) in sorted(payload.items()):
        block=check(k,old,data)
        rows.extend(block)
        print(k,len(block),max(q["gap"] for q in block),flush=True)
    a.need(len(rows)==516,"coverage")
    a.rt.write_table(out/"arc_check.csv",rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.root,args.out)
