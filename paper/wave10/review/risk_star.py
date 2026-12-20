"""One-coordinate changes that witness the need to read every active future variable."""
import numpy as np
if __package__:
    from . import risk_renew_witness as w
else:
    import risk_renew_witness as w

Z,need=w.Z,w.need
GRID=np.arange(-70,71,dtype=np.int64)
AMPS=(801,1299)


def active(p):
    return [0,1,2,3] if len(w.plan(p["age"],p["L"]))>1 else [1,2,3]


def levels(p):
    return [w.plan(p["age"],p["L"]),GRID.tolist(),GRID.tolist(),list(AMPS)]


def projected(k,v):
    x,y=w.b.direction(v).T
    a=(k*k-10000)/(k*k+10000)
    b=200*k/(k*k+10000)
    return np.stack([x*a[:,None]-y*b[:,None],y*a[:,None]+x*b[:,None]],-1)


def linear(p,v):
    """Proposal ordering only. The proof never relies on the adjoint or the sign of a float."""
    rot=projected(GRID,v)
    base=float(p["held"])
    axes=levels(p)
    value=np.full(tuple(len(j) for j in axes),base)
    for j,row in enumerate(p["derivatives"]):
        g=np.array(row["gradient"])
        need(row["r"]==axes[0][j],"date alignment")
        s=rot[:,0]@g[:2]
        t=rot[:,1]@g[2:]
        value[j]+=((s[:,None]+t[None,:])[:,:,None]*(np.array(AMPS)/1000.))-g@v
    return value


def stars(price,p,per_sign=1):
    """Rank centers by the smallest strict margin to a one-coordinate opposite."""
    axes=levels(p)
    acts=active(p)
    need(price.shape==tuple(map(len,axes)) and np.isfinite(price).all(),"candidate tensor")
    opts=[]
    for sign in (-1,1):
        cost=price*sign
        quality=cost.copy()
        partners={}
        for j in acts:
            quality=np.minimum(quality,-cost.min(axis=j,keepdims=True))
            partners[j]=cost.argmin(axis=j,keepdims=True)
        for _ in range(per_sign):
            loc=np.unravel_index(np.argmax(quality),quality.shape)
            margin=quality[loc]
            if margin<=0:
                break
            keys=[loc]
            for j in acts:
                left=list(loc)
                left[j]=0
                left[j]=partners[j][tuple(left)]
                keys.append(tuple(left))
            opts.append(dict(sign=sign,margin=float(margin),
                     points=[[int(axis[i]) for axis,i in zip(axes,q)] for q in keys],
                     estimates=[float(price[q]) for q in keys]))
            # A second proposal must move at least one angle by ten grid steps or use a new date or scale.
            i,y,x,b=loc
            quality[i,max(0,y-9):y+10,max(0,x-9):x+10,b]=-np.inf
    return sorted(opts,key=lambda a:-a["margin"])


def probe(row,p):
    r,y,x,b=row
    need(all(type(v) is int and v in s for v,s in zip(row,levels(p),strict=True)),"input support")
    return dict(r=r,trial=[y,x,b] if r<p["L"] else [])


def shape(points,p):
    keys=active(p)
    need(len(points)==len(keys)+1,"coverage")
    for trial in points:
        probe(trial,p)
    for j,other in zip(keys,points[1:],strict=True):
        need([k for k,(x,y) in enumerate(zip(points[0],other,strict=True)) if x!=y]==[j],
             "not a coordinate neighbor")
    return keys


def dependencies(signs):
    a=np.asarray(signs).reshape((2,)*4)
    need((np.abs(a)==1).all(),"non-strict vertex")
    return [j for j in range(4) if np.any(np.diff(a,axis=j))]


def basis(k):
    x=(k*k-10000)/(10000+k*k)
    y=200*k/(10000+k*k)
    return np.stack([np.ones_like(x),x,y,x*x-y*y,2*x*y],-1)


def interpolate(values):
    idx=[0,35,70,105,140]
    matrix=basis(GRID)
    extend=matrix@np.linalg.inv(matrix[idx])
    return np.einsum("ji,rikb,lk->rjlb",extend,values,extend,optimize=True)


def nominations(state,maps,u,v,p):
    L=p["L"]
    op=w.flow.Flux(64,21,1000.,.0025)
    base=w.b.constant(op,40,state,maps,u,v,L)
    need(abs(base["cost"][-1]-p["held"])<1.e-9,"inconsistent frozen input")
    labels=levels(p)
    angles=[-70,-35,0,35,70]
    drives=[w.coordinates([i,j,b],v) for i in angles for j in angles for b in AMPS]
    guess=[]
    for r in labels[0]:
        if r==L:
            q=np.full(len(drives),p["held"])
        else:
            q=w.corrections(op,base,r,drives)
        guess.append(q.reshape(5,5,2))
    return np.stack(guess)


def signed(d):
    return int(d["lower"]>0)-int(d["upper"]<0) if "failed" not in d else 0


def prove(state,jets,maps,u,v,p,transform):
    import time
    clock=time.monotonic()
    rows=[]
    attempts=[]
    known={}
    values=None
    for method in ("adjoint","interpolated"):
        if method=="adjoint":
            proposals=stars(linear(p,v),p)
        else:
            values=nominations(state,maps,u,v,p)
            proposals=stars(interpolate(values),p,per_sign=2)
        for opt in proposals:
            shape(opt["points"],p)
            indices=[]
            for z in opt["points"]:
                q=probe(z,p)
                key=(q["r"],*q["trial"])
                if key not in known:
                    entry=w.certify(state,jets,u,v,p["L"],q,transform)
                    known[key]=len(rows)
                    rows.append(dict(q,result=entry))
                indices.append(known[key])
            signs=[signed(rows[i]["result"]) for i in indices]
            ok=bool(signs[0]) and all(s==-signs[0] for s in signs[1:])
            attempts.append(dict(opt,method=method,ids=indices,success=ok))
            if ok:
                break
        if attempts and attempts[-1]["success"]:
            break
    return dict(rows=rows,attempts=attempts,table=values.tolist() if values is not None else None,
                seconds=time.monotonic()-clock)


def check(d,p,u):
    need(d["seconds"]>=0,"time")
    results=d["rows"]
    used=set()
    seen=set()
    fee=w.z.a.near(sum(w.z.a.number(x)**2 for x in u)/800,Z)
    for i,z in enumerate(results):
        key=(z["r"],*z["trial"])
        need(key not in seen,"duplicate price")
        seen.add(key)
        proof=z["result"]
        if "failed" in proof:
            need(set(proof)=={"failed"},"partial price")
            continue
        need(len(proof["bills"])==p["L"]+1 and proof["bills"][0]==fee and proof["error"]>0
             and len(proof["radii"])==2 and all(0<=q<Z for q in proof["radii"])
             and sum(proof["bills"])-proof["error"]==proof["lower"]
             and sum(proof["bills"])+proof["error"]==proof["upper"],"bill")
    answer=[]
    for opt in d["attempts"]:
        shape(opt["points"],p)
        need(not answer and opt["method"] in ("adjoint","interpolated") and opt["margin"]>0,
             "selection order")
        flags=[]
        for i,point in zip(opt["ids"],opt["points"],strict=True):
            need(type(i) is int and 0<=i<len(results),"price lookup")
            used.add(i)
            item=results[i]
            need({k:item[k] for k in ("r","trial")}==probe(point,p),"wrong conditional scenario")
            flags.append(signed(item["result"]))
        ok=bool(flags[0]) and all(f==-flags[0] for f in flags[1:])
        need(ok==opt["success"],"decision star")
        if ok:
            answer=flags
    need(used==set(range(len(results))),"orphan bill")
    need(d["table"] is not None or answer,"missing fallback")
    return (answer+[0]*5)[:5]
