"""Match private grouping checks to the parent and release lossless differences only."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import replay_wave10_width as study, export_wave10_precision as ref

s, need, ident = study.s, study.need, study.ident
DEST = ROOT/"results/wave10_archive/panel_width"
VERSION = ("c943d7433baf6e400a1e0f9a1783b9e0750b64c8",
           "acb1a8f41dfcaa4349ee34bb7f69ad0a3e963ba7cfb5d9fd77f14cc4c2b1b7ba")
LOCK = study.run.read(study.LOCK)
LANES = {"P":study.INDEX["R"], **study.INDEX}
SLOTS = tuple((k,i) for k,v in LANES.items() for i in v)
PAIRS = tuple((SLOTS.index((a,i)),SLOTS.index((b,i))) for a,b in ("PR","RN","RF","NF")
              for i in LANES[b] if i in LANES[a])
NAMES = ("action","field","effort","cumulative","alarm")
PLAN = dict(costs=((13,5,256,4),"<u4"),first=((13,256,4),"<u2"),code=((13,256),"|u1"),
            when=((16,256,5),"<i2"))
SHARD = 32


def roster():
    tasks = study.roster()
    need((LOCK["git_commit"],LOCK["source_sha256"])==VERSION and
         LOCK["protocol"]==study.digest(study.DOC) and LOCK["parent"]==ident(ref.FROZEN) and
         LOCK["config_sha256"]==ident(tasks) and len(tasks)==LOCK["jobs"]==320 and
         LOCK["periods_per_complete"]==study.PERIODS==1664000 and len(PAIRS)==16,"Unbound width study")
    return tasks


def different(x,y):
    """One-based first disagreement on each start. Both NaNs count as equal."""
    need(x.shape==y.shape and x.ndim in (2,3) and x.dtype==y.dtype, "Unmatched comparison")
    mask=x!=y
    if x.dtype.kind=="f":
        mask &= ~(np.isnan(x)&np.isnan(y))
    if x.ndim==3:
        mask=mask.any(-1)
    return ref.tick(mask).astype("<i2")


def pairwise(tracks):
    need(len(tracks)==18 and all(tuple(t)==NAMES for t in tracks), "Missing branch")
    return np.stack([np.column_stack([different(tracks[i][k],tracks[j][k]) for k in NAMES])
                     for i,j in PAIRS])


def reference_index():
    return [i for _,i in SLOTS[5:]]


def encode(data,when):
    """XOR each new value against the same policy in the parent. No precision is lost."""
    packed=dict(when=when)
    for k in ("costs","first","code"):
        unsigned=data[k].view(PLAN[k][1])
        packed[k]=unsigned[5:] ^ unsigned[reference_index()]
    return packed


def decode(original,packed):
    need(set(packed)==set(PLAN), "Incomplete width record")
    for k,(shape,kind) in PLAN.items():
        need(packed[k].shape==shape and packed[k].dtype.str==kind, "Wrong shape or type for "+k)
    decoded={}
    for k in ("costs","first","code"):
        value=original[k]
        new=(packed[k]^value[reference_index()].view(PLAN[k][1])).view(value.dtype)
        decoded[k]=np.concatenate((value,new))
    return decoded


def validate_values(original,packed,marks):
    data=decode(original,packed)
    when=packed["when"]
    if bool(original["aborted"]):
        need(not marks and (when==-2).all() and all(not packed[k].any() for k in data),
             "Aborted panel misrepresented")
        return data
    need(((when==-1)|((when>0)&(when<=s.H))).all() and len(marks)==18 and
         all(len(d)==len(NAMES) and all(ref.checksum(q) for q in d) for d in marks),
         "Unsupported disagreement dates or fingerprints")
    offset=0
    for label,positions in LANES.items():
        size=len(positions)
        if label!="P":
            # Per-policy validation and gain normalization always use this call's own zero row.
            check={k:v[offset:offset+size] for k,v in data.items()}
            check["aborted"]=original["aborted"]
            ref.validate_arrays(check,False,arms=size)
        offset+=size
    for j,(i,k) in enumerate(PAIRS):
        for col in range(len(NAMES)):
            if marks[i][col]==marks[k][col]:
                need((when[j,:,col]==-1).all(), "Equal tensors with a recorded discrepancy")
        for row,period in enumerate(s.ENDS):
            a,b=(data["costs"][t,row] for t in (i,k))
            for field,column in ((0,3),(1,1),(2,2)):
                diff=(a[:,field]!=b[:,field]) & ~(np.isnan(a[:,field])&np.isnan(b[:,field]))
                t=when[j,:,column]
                need(np.all(~diff|((t>0)&(t<=period))), "Endpoint disagreement precedes the first difference")
        # Different first alarms imply a changed recorded flag no later than the earlier positive date.
        u,v=data["first"][i],data["first"][k]
        bound=np.minimum(np.where(u>0,u,501),np.where(v>0,v,501))
        at=when[j,:,4,None]
        need(np.all((u==v)|((at>0)&(at<=bound))) and
             np.all((data["code"][i]==data["code"][k])|((at[:,0]>0)&(at[:,0]<=bound[:,2]))),
             "Missing alarm disagreement")
    return data


def traces(trace):
    import torch
    from pde_wm.wave10.common import tensor_id
    t=trace["trace"]
    n=s.N
    cost=t["cumulative"].numpy()
    zero=cost[:n]
    values=[]
    fingerprints=[]
    for j in range(len(trace["labels"])):
        sl=slice(j*n,(j+1)*n)
        block={k:t[k][sl] for k in NAMES[:-1]}
        valid=np.isfinite(zero)&(zero>0)&np.isfinite(cost[sl])
        with np.errstate(divide="ignore",invalid="ignore",over="ignore"):
            gain=np.where(valid,(zero-cost[sl])/np.maximum(zero,1.e-6)*100.,np.nan)
        flags=[t[k][sl] for k in ("physical_flag","latent_flag","module")]
        flags.append(torch.from_numpy(~np.isfinite(gain)))
        block["alarm"]=torch.stack([x.to(torch.uint8) for x in flags],dim=-1)
        fingerprints.append([tensor_id(x) for x in block.values()])
        values.append({k:x.numpy() for k,x in block.items()})
    return values,fingerprints


def validate_record(r,c,gpu):
    need(r["configuration"]==c and r["experiment_id"]==c["experiment_id"] and
         r["device"]=="cuda" and type(r["card"]) is int and r["card"]>=0 and r["pid"]>0 and r["node"]
         and r["status"]=="complete" and r["exit_code"]==0 and r["runtime"]>0 and r["failure_reason"] is None
         and (r["git_commit"],r["source_sha256"])==VERSION and c["parent"]==gpu["experiment_id"],
         "Unmatched width assignment")
    for item in r["earlier_attempts"]:
        need(item["experiment_id"]==c["experiment_id"] and item["configuration"]==c and
             (item["git_commit"],item["source_sha256"])==VERSION and item["status"] in ("failed","interrupted")
             and item["failure_reason"] and item["failure_reason"]!="numerical" and not item.get("metrics"),
             "Unaccounted prior execution")
    study.verify_receipt(r["metrics"],c,gpu["metrics"])


def extract(arg):
    import torch
    from pde_wm.wave10.common import load, sha
    torch.set_num_threads(1)
    i,c,pair,proof=arg
    need(c["block"]==i and c["parent"]==pair[1]["experiment_id"],"Mismatched block number")
    cpu,_=ref.record(pair[0])
    gpu,parent_path=ref.record(pair[1])
    ref.validate_pair([cpu,gpu],pair,i,proof)
    r=study.completed(c,LOCK)
    folder=study.JOBS/c["experiment_id"]
    dest=folder/Path(r["artifact_path"]).name
    r.pop("launch",None)
    r["earlier_attempts"]=[]
    for d in sorted(folder.glob("attempt_*")):
        if d==dest:
            continue
        item=ref.parse((d/("interrupted.json" if (d/"interrupted.json").exists() else "run.json")).read_bytes())
        item.pop("launch",None)
        r["earlier_attempts"].append(item)
    validate_record(r,c,gpu)
    m=gpu["metrics"]
    arrays=[]
    tracks=[]
    marks=[]
    if m["numerical_abort"]:
        original=ref.blank(True)
        packed={k:np.zeros(shape,dtype=dt) for k,(shape,dt) in PLAN.items()}
        packed["when"].fill(-2)
    else:
        bank=load(s.FOLDER/"banks"/f"jets_{c['ds']}_multi_jump_confirm_r1_x1.pt")
        from pde_wm.wave10.common import tensor_id
        need(tensor_id(bank["initial"])==cpu["metrics"]["initial_id"]["test_id"], "Wrong initial conditions")
        initial=bank["initial"].square().flatten(1).mean(-1).mul(.5).numpy()
        for name in LANES:
            tag="R" if name=="P" else name
            path=parent_path if name=="P" else dest/name
            hashes=(dict(trace=m["trace_sha256"],scores=m["scores_sha256"])
                    if name=="P" else r["metrics"]["panels"][name])
            need(sha(path/"panel.pt")==hashes["trace"] and sha(path/"panel.json")==hashes["scores"],
                 "Different archived panel")
            out=ref.parse((path/"panel.json").read_bytes())
            study.verify_call(tag,out,m,c["evaluation"])
            trace=load(path/"panel.pt")
            with np.errstate(divide="ignore",over="ignore",invalid="ignore"):
                arrays.append(ref.paid_arrays(trace,out,initial,policies=study.CALLS[tag]))
            rows,fingerprints=traces(trace)
            tracks.extend(rows)
            marks.extend(fingerprints)
        original=arrays[0]
        data={k:np.concatenate([panel[k] for panel in arrays]) for k in ("costs","code","first")}
        packed=encode(data,pairwise(tracks))
        for key,rebuilt in decode(original,packed).items():
            need(rebuilt.tobytes()==data[key].tobytes(),"Inexact endpoint recovery")
    ref.validate_arrays(original,bool(m["numerical_abort"]))
    validate_values(original,packed,marks)
    r["fingerprints"]=marks
    r["parent_arrays"]=array_hash(original)
    return r,packed


def array_hash(arrays):
    h=sha256()
    for k in sorted(arrays):
        x=arrays[k]
        h.update(str((k,x.shape,x.dtype.str)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def emit(out,workers):
    tasks=roster()
    groups=ref.roster()
    study.settled()
    for c in tasks:
        study.completed(c,LOCK)
    proof=study.parent.clearance(ref.FROZEN)
    need(workers>=1,"At least one exporter required")
    out.mkdir(parents=True,exist_ok=False)
    doc=dict(lock=LOCK,files={})
    with ProcessPoolExecutor(workers) as pool:
        for start in range(0,320,SHARD):
            tag=f"blocks_{start:03d}"
            batch=[(i,tasks[i],groups[i],proof) for i in range(start,start+SHARD)]
            values={k:[] for k in PLAN}
            h=sha256()
            with gzip.GzipFile(str(out/(tag+".jsonl.gz")),mode="wb",mtime=0,compresslevel=6) as f:
                for r,data in pool.map(extract,batch):
                    raw=(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n").encode()
                    f.write(raw)
                    h.update(raw)
                    for k in PLAN:
                        values[k].append(data[k])
            file=out/(tag+".npz")
            ref.write_arrays(file,{k:np.stack(v) for k,v in values.items()})
            doc["files"][tag]=dict(ledger=h.hexdigest(),observations=sha256(file.read_bytes()).hexdigest())
            print("Checked",start+SHARD,"blocks",flush=True)
    (out/"manifest.json").write_bytes((json.dumps(doc,indent=2)+"\n").encode())


def records(folder=DEST,*,history=None):
    tasks=roster()
    doc=ref.parse((folder/"manifest.json").read_bytes())
    tags=[f"blocks_{i:03d}" for i in range(0,320,SHARD)]
    need(doc["lock"]==LOCK and list(doc["files"])==tags, "Width manifest changed")
    parents=ref.records(folder.parent/"jets_precision",history=history)
    for b,tag in enumerate(tags):
        path=folder/(tag+".npz")
        need(sha256(path.read_bytes()).hexdigest()==doc["files"][tag]["observations"],
             "Broken width observation digest")
        with np.load(path,allow_pickle=False) as archive:
            arrays={k:archive[k] for k in archive.files}
            need(set(arrays)==set(PLAN) and len(archive.files)==len(PLAN)
                 and all(len(x)==SHARD for x in arrays.values()),"Missing width observations")
        h=sha256()
        with gzip.open(folder/(tag+".jsonl.gz"),"rb") as f:
            for j in range(SHARD):
                line=next(f)
                h.update(line)
                row=ref.parse(line)
                pair,original=next(parents)
                validate_record(row,tasks[b*SHARD+j],pair[1])
                need(array_hash(original)==row["parent_arrays"],"Different parent array")
                packed=ref.content(arrays,j)
                data=validate_values(original,packed,row["fingerprints"])
                yield row,data,packed["when"]
            need(not f.read(1) and h.hexdigest()==doc["files"][tag]["ledger"], "Damaged width ledger")
    need(next(parents,None) is None,"Extra parent")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--history",type=Path)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    if a.verify:
        print("Verified",sum(1 for _ in records(a.out,history=a.history)),"technical replays")
    else:
        emit(a.out,a.workers)
