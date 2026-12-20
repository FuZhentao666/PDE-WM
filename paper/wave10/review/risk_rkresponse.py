"""Recover the linear angular response from published switch inputs and check every work enclosure."""
from __future__ import annotations
import argparse
import hashlib
import os
from pathlib import Path
import time

import numpy as np
if __package__:
    from . import risk_rkcert as cert
else:
    import risk_rkcert as cert

rr,guard,need=cert.rr,cert.audit,cert.need


def compatible(name,digest):
    data=Path(name).read_bytes().replace(b"\r\n",b"\n")
    return digest in (hashlib.sha256(data).hexdigest(),hashlib.sha256(data.replace(b"\n",b"\r\n")).hexdigest())


def linear_response(pair,initial,spec,work):
    """Uses only an incoming pair, its old drive, numerical constants and the saved prior enclosure."""
    n,k,h,count=(spec[q] for q in ("grid","cutoff","dt","substeps"))
    need(work.shape==(count,2,len(cert.NAMES)),"work axes")
    params=cert.setup(n,k,spec["reynolds"],h)
    fields,change=guard.canonical(pair)
    need(fields.shape[-1]==n and not fields[:,~params[0]].any() and np.all(guard.norm(fields)<64.)
         and 1<=count<=80,"outside domain")
    a=initial.reshape(2,2)
    length=np.linalg.norm(a,axis=1)
    need(((length>=.7)&(length<=1.4)).all(),"old amplitude")
    ref=a/length[:,None]
    base=np.zeros((2,5,n,n),np.complex128)
    base[:,0]=fields
    radius=np.zeros((2,3))
    matrix=np.zeros((5,5))
    error=np.zeros(2)
    lost=np.zeros(2,bool)
    for step in range(count):
        lost|=np.any(radius>4096.,axis=1)
        error[lost],radius[lost]=0.,0.
        base,radius,dmat,pad=cert.rk4(params,h,base,radius)
        matrix+=dmat
        error=cert.up(error+pad)
        current=cert.range_of_work(matrix,error,ref,radius,change)
        need(np.isfinite(current).all(),"invalid work")
        current[lost,0]=-np.inf
        current[lost,1:7]=np.inf
        np.testing.assert_array_equal(current,work[step],err_msg="different RK enclosure")
    g=matrix[0,1:]+matrix[1:,0]
    axes=g.reshape(2,2)
    along=(axes*ref).sum(1)
    normal=axes[:,1]*ref[:,0]-axes[:,0]*ref[:,1]
    return np.stack((along,normal),axis=-1),matrix


def read(folder,checked,idx,lo,hi):
    job=rr.ledger(folder)["jobs"][idx]
    name=rr.part(job["name"],lo,hi)
    a,r=rr.load(folder,name)
    val,z=rr.load(checked,name)
    need(z["job"]==job and z["source"]==r["sha256"] and r["spec"]==job["spec"] and
         r["input_sha256"]==rr.sha(folder/(job["name"]+"_source.npz")),"missing parent")
    for record in (r,z):
        need((record["index"],record["lo"],record["hi"])==(idx,lo,hi),"chunk assignment")
    need(compatible(cert.__file__,z["cert_sha256"]) and compatible(guard.__file__,z["guard_sha256"]),
         "different work source")
    link=dict(index=idx,lo=lo,hi=hi,job=job,work=z["sha256"],pair=r["sha256"],
              reader=rr.sha(__file__),cert=z["cert_sha256"],guard=z["guard_sha256"])
    return name,a,val["path"],link


def part(folder,checked,out,idx,lo,hi):
    tic=time.perf_counter()
    name,a,work,info=read(folder,checked,idx,lo,hi)
    if (out/(name+".json")).is_file():
        _,q=rr.load(out,name)
        need(all(q[k]==v for k,v in info.items()),"incompatible existing response")
        print(name,"already checked",flush=True)
        return
    with np.errstate(over="raise",invalid="raise",divide="raise"):
        entries=[linear_response(x,u,info["job"]["spec"],p)
                 for x,u,p in zip(a["pair"],a["initial"],work,strict=True)]
    need(len(entries)==hi-lo,"incomplete input")
    result=dict(components=np.stack([z[0] for z in entries]),matrix=np.stack([z[1] for z in entries]),
                terminal=work[:,-1],initial=a["initial"])
    seconds=time.perf_counter()-tic
    out.mkdir(exist_ok=True,parents=True)
    rr.save(out,name,result,dict(info,seconds=seconds,pid=os.getpid()))
    print(name,hi-lo,round(seconds,3),flush=True)


def combine(folder,checked,out,size,dest):
    log=rr.ledger(folder)
    path={}
    labels=set()
    links=[]
    for i,lo,hi in rr.chunks(folder,size):
        name,a,work,info=read(folder,checked,i,lo,hi)
        data,s=rr.load(out,name)
        need(all(s[k]==v for k,v in info.items()) and name not in labels,"link or duplicate")
        labels.add(name)
        np.testing.assert_array_equal(data["terminal"],work[:,-1])
        np.testing.assert_array_equal(data["initial"],a["initial"])
        need(data["matrix"].shape==(hi-lo,5,5) and data["components"].shape==(hi-lo,2,2),"coefficient axes")
        links.append([name,s["sha256"],s["pair"],s["work"],s["seconds"]])
        path.setdefault(i,{})[lo]=data
    for ext in ("json","npz"):
        need({p.stem for p in out.glob("*."+ext)}==labels,"unexpected entry")
    jobs=log["jobs"]
    arrays={k:np.stack([np.concatenate([path[i][q][k] for q in sorted(path[i])]) for i in range(len(jobs))])
            for k in path[0][0]}
    need(all(j["config"]["n"]==arrays["terminal"].shape[1] for j in jobs),"missing start")
    dest.mkdir(exist_ok=False,parents=True)
    rr.save(dest,"linear",arrays,dict(links=links,jobs=jobs,reader=rr.sha(__file__),
                                   revision=log["revision"],size=size,ledger=rr.sha(folder/"ledger.json")))
    print(len(labels),"chunks",arrays["terminal"].shape,round(sum(z[-1] for z in links),2),"CPU seconds")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("checked",type=Path)
    p.add_argument("out",type=Path)
    op=p.add_mutually_exclusive_group(required=True)
    op.add_argument("--part",nargs=3,type=int)
    op.add_argument("--merge",type=Path)
    p.add_argument("--size",type=int,default=4)
    a=p.parse_args()
    if a.part:
        part(a.folder,a.checked,a.out,*a.part)
    else:
        combine(a.folder,a.checked,a.out,a.size,a.merge)
