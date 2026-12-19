"""Extract and replay vorticity growth checks on the complete E4 diagnostic ledger."""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_enstrophy as audit, wave10_phase as ph
from pde_wm.wave10.bank import case, energy
from pde_wm.wave10.common import ROOT as WORK, tensor_id
from pde_wm.wave10.recipes import recipe
from pde_wm.wave10.study import write_csv
from scripts.extract_wave10_traces import job

DEST = ROOT/"results/wave10_archive/failure"
FILE = "growth.jsonl.gz"


def registry():
    for group in ("e4_check","isolate","replay"):
        for c in recipe(group):
            if c["env"] in ("jets","turb"):
                yield group,c


def encode(x):
    v = np.ascontiguousarray(x,dtype="<f4")
    return dict(sha256=hashlib.sha256(v.tobytes()).hexdigest(),n=len(v),
                values=base64.b64encode(v.view(np.uint8).reshape(-1,4).T.tobytes()).decode())


def decode(obj):
    b = base64.b64decode(obj["values"],validate=True)
    x = np.frombuffer(b,dtype=np.uint8).reshape(4,-1).T.copy().view("<f4").reshape(obj["n"],501)
    if hashlib.sha256(x.tobytes()).hexdigest()!=obj["sha256"]:
        raise ValueError("Changed enstrophy payload")
    return x


def extract(out):
    out.mkdir(parents=True,exist_ok=True)
    with gzip.GzipFile(filename=str(out/FILE),mode="wb",mtime=0,compresslevel=6) as f:
        for group,c in registry():
            m,t = job(c)
            bank = case(c["env"],42,c["schedule"],"e4",c.get("refine",1))
            if m["input_id"]!=bank["input_id"] or m["pair_id"]!=bank["pair_id"]:
                raise ValueError("Unpaired trace")
            initial = energy(bank["initial"])
            field = np.column_stack((initial.numpy(),t["field"]))
            amp = bank["forcing"][:,:,2].abs()
            stop = m.get("valid_action_prefix",[500]*len(initial))
            if not (amp<=audit.MAX_LOAD).all() or not np.allclose(t["state_energy"],field[:,:-1],
                                                                rtol=0,atol=0,equal_nan=True):
                raise ValueError("Incorrect forcing or timestamp")
            eligible = np.arange(500)<np.array(stop)[:,None]
            first = audit.first((t["module"]!=0)&eligible)
            phys = audit.first(t["physical_flag"]&eligible)
            row = dict(phase=group,configuration=c,exposure=stop,input_id=m["input_id"],pair_id=m["pair_id"],
                       action=m["action_sha256"],initial=tensor_id(bank["initial"]),forcing=tensor_id(bank["forcing"]),
                       max_forcing=float(amp.max()),first_nonfinite=first.tolist(),physical=phys.tolist(),field=encode(field))
            f.write((json.dumps(row,allow_nan=False,separators=(",",":"))+"\n").encode())
    print("Wrote",out/FILE)


# Keep the original E4 diagnostic geometry. Recheck the archived decisions
# against both the actual Linux simulator input and the local reconstruction.
CONTROL_HASHES = {
    "windows": "d2a3772822fc0e7efbc950fe05ec8902a18c6e662323063e1770de4e5ade2deb",
    "linux": "69260c6fb864abe9d384c8bb9794d8abd8e2d154b2eb1886e15872f3e2ea2208",
}


def reference_limits(pde, runtime):
    from types import SimpleNamespace

    bounds = {"native": audit.bound(pde)}
    native = pde.ctrl_curls.detach().cpu().double().numpy()
    for name, expected in CONTROL_HASHES.items():
        data = gzip.decompress((runtime/(name+"_curls.f32.gz")).read_bytes())
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Changed E4 input field for "+name)
        field = np.frombuffer(data,dtype="<f4").reshape(8,64,64).copy()
        # Input agreement only. Never use this tolerance to compare any statistic.
        if (np.linalg.norm(field-native) > 1.e-6*np.linalg.norm(native)
                or np.max(np.abs(field-native)) > 6.e-5):
            raise ValueError("Mismatched E4 actuator geometry")
        frozen = SimpleNamespace(ctrl_curls=torch.from_numpy(field), kf=pde.kf,
                                 dt=pde.dt, substeps=pde.substeps)
        bounds[name] = audit.bound(frozen)
    return bounds


def compare_limits(data, stop, bounds):
    growth = audit.check(data[:,1:],data[:,0],bounds["windows"]["step"],stop)
    for name in ("native","linux"):
        other = audit.check(data[:,1:],data[:,0],bounds[name]["step"],stop)
        if not all(np.array_equal(growth[k],other[k],equal_nan=True) for k in growth):
            raise ValueError("Platform changed a growth diagnostic for "+name)
        # Equal counts under ordered scalar thresholds mean equal event sets.
    return growth


def summarize(out,archive=None):
    items = list(registry())
    canonical = {}
    if archive is not None:
        from pde_wm.wave10.records import read_records
        for r in read_records(archive,["e4"]):
            canonical[r["experiment_id"]] = r
    paths,blocks = [],[]
    runtime = (archive/"wave10_archive" if archive is not None else DEST.parent)/"runtime"
    bounds = {e:reference_limits(ph.operators(e,0)[0],runtime) for e in ("jets","turb")}
    limits = {e:b["windows"] for e,b in bounds.items()}
    signatures = {}
    with gzip.open(out/FILE,"rb") as f:
        for line,(phase,c) in zip(f,items,strict=True):
            rec = json.loads(line)
            eid = c["experiment_id"]
            if rec["phase"]!=phase or rec["configuration"]!=c or rec["max_forcing"]>audit.MAX_LOAD:
                raise ValueError("Incorrect block identity or forcing")
            env,mode = c["env"],c["schedule"]
            key = env,mode
            ids = rec["initial"],rec["forcing"],rec["input_id"]
            if signatures.setdefault(key,ids)!=ids:
                raise ValueError("Exogenous inputs changed")
            if archive is not None:
                original = canonical[eid]
                m = original["metrics"]
                if (original["configuration"]!=c or m["action_sha256"]!=rec["action"]
                        or m["pair_id"]!=rec["pair_id"] or m["input_id"]!=rec["input_id"]
                        or rec["exposure"]!=m.get("valid_action_prefix",[500]*32)):
                    raise ValueError("Canonical public record mismatch")
                for a,b in (("first_nonfinite","first_nonfinite"),("first_physical","physical")):
                    masked = np.where(np.asarray(m[a])<=np.asarray(rec["exposure"]),m[a],-1)
                    if masked.tolist()!=rec[b]:
                        raise ValueError("Changed event window")
            data = decode(rec["field"])
            if data.shape!=(32,501):
                raise ValueError("Unbalanced trajectories")
            cap = limits[env]["step"]
            r = compare_limits(data,rec["exposure"],bounds[env])
            bad = np.array(rec["first_nonfinite"])
            alarm = np.array(rec["physical"])
            above = r["first"]>0
            pre = above&(bad>0)&(r["first"]<bad)
            early = above&(alarm>0)&(r["first"]<alarm)
            head = dict(experiment_id=eid,phase=phase,environment=env,schedule=mode,method=c["method"],
                        training=c["seed"],refine=c.get("refine",1),scale=c.get("scale",1.),step_bound=cap)
            blocks.append(dict(**head,n=len(data),steps=int(r["exposed"].sum()),checked=int(r["checked"].sum()),
                               nonfinite=int((bad>0).sum()),physical=int((alarm>0).sum()),excess=int(above.sum()),
                               pre_nonfinite=int(pre.sum()),pre_physical=int(early.sum()),
                               excess_without_nonfinite=int((above&(bad<0)).sum())))
            for i in range(len(data)):
                info = {k:(x[i].item() if np.isfinite(x[i]) else None) for k,x in r.items()}
                paths.append(dict(experiment_id=eid,path=i,nonfinite=int(bad[i]),physical=int(alarm[i]),**info))
    write_csv(out/"growth_by_run.csv",blocks)
    write_csv(out/"growth_paths.csv",paths)
    (out/"growth_bounds.json").write_text(json.dumps(limits,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(len(blocks),"runs",len(paths),"paths",sum(r["checked"] for r in blocks),"finite transitions")
    print("rms growth ceiling",[(k,round(x["step"],6)) for k,x in limits.items()])
    for phase in ("e4_check","replay"):
        for e in ("jets","turb"):
            rs = [r for r in blocks if r["environment"]==e and r["phase"]==phase and r["method"]=="ph"]
            for f,s in sorted({(r["refine"],r["scale"]) for r in rs}):
                rows = [r for r in rs if r["refine"]==f and r["scale"]==s]
                print(phase,e,f,s,*[sum(v[k] for v in rows) for k in
                      ("n","nonfinite","physical","excess","pre_nonfinite","pre_physical","excess_without_nonfinite")])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--extract",action="store_true")
    p.add_argument("--results",type=Path,default=ROOT/"results")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.extract:
        extract(args.out)
    summarize(args.out,None if args.extract else args.results)


if __name__=="__main__":
    main()
