"""Sensor-only net-cost gates and learned zero-policy terminal values."""
import json
import time
from pathlib import Path
import numpy as np
import torch

from pde_wm import wave10_risk_panels as panel, wave10_risk_predict as pred
from pde_wm.wave10.common import sha, load, base
from pde_wm.wave10_risk_io import ROOT, entries, records, read, digest

LABEL_REV = "2bf8163edc329208bf7db53267ca4672cd24a972"
ALPHA = .10


def canonical(x, sensors):
    """Remove arbitrary observer coordinates, retain causal readings, past actions and readout."""
    k = 4*(sensors+8)
    return torch.cat((x[..., :k], x[..., -9:]), -1)


def terminal_x(z, direction, length):
    energy = .5*z.double().square().sum(-1, keepdim=True)
    age = energy.new_ones(energy.shape)*length/500
    if age.shape != energy.shape:
        raise ValueError("Expected one remaining time per state")
    return torch.cat((energy, z.double() @ direction.double(), age), -1)


def size(u, left):
    """Fixed before calibration. Last axis indexes physical commands."""
    if torch.is_tensor(u):
        return (.002+u.square().mean(-1).sqrt())*torch.as_tensor(left, device=u.device, dtype=u.dtype).sqrt()
    return (.002+np.sqrt(np.mean(u*u, axis=-1)))*np.sqrt(left)


def examples(c, y, projection=None):
    assert c["policy"] == "raw" and c["horizon"] == 500 and tuple(c["periods"]) == panel.DATES
    idx = y["positions"]
    assert (idx+1).tolist() == list(c["periods"])
    values = y["branch"]
    r, n = len(idx), c["n"]
    assert values.shape == (r,500,5,n,3)
    u = y["action"][idx, :, None]*values.new_tensor(panel.SCALES)[None, None, :, None]
    fee = .01*u.square().mean(-1)
    physical = values[..., 0]+values[..., 1]
    diff = physical.sum(1).transpose(1, 2)+fee
    direct = physical[torch.arange(r), idx].transpose(1, 2)+fee
    free = values[:, :, 0, :, 2].sum(1)
    assert not torch.any(diff[...,0]) and not torch.any(fee[...,0])
    assert torch.allclose(direct[..., -1], y["proposed"][idx]-y["initial_free"][idx], atol=1.e-9, equal_nan=True)
    x = canonical(y["x"][idx], y["y"].shape[-1])
    left = (500-idx[:,None,None]).expand(-1,n,1)
    out = dict(x=x, u=u, diff=diff, direct=direct, left=left, free=free)
    if projection is not None:
        out["tx"] = terminal_x(y["projected"][idx], projection, left)
    invalid = y["bad"].int().cumsum(0)[idx] > 0
    for key, a in out.items():
        if key == "left":
            continue
        a = a.double().clone()
        a[invalid] = torch.nan
        out[key] = a
    return {k:z.flatten(0,1).numpy() for k,z in out.items()}


def gather(jobs, env, name, terminal=False):
    chunks, receipts, starts = [], [], []
    for c, path, chain in jobs:
        if c["env"] != env or c["proposal"] != name:
            continue
        y = records(path)
        m = read(path/"summary.json")
        assert c["policy"] == "raw" and not m["invalid_targets"]
        starts.extend(m["source"]["starts"])
        projection = None
        if terminal:
            bank, proof = panel.v.inputs(env, c["initial"], c["noise"], c["n"], c["horizon"])
            assert proof == m["source"]
            basis = load(base(env, m["fit"][0])/"anchor.pt")["anchor"]["pod_basis"]
            projection = basis.double().T @ bank["original_readout"].double()
        chunks.append(examples(c, y, projection))
        receipts.append(dict(config=c, label=path.parent.name, sha=chain[-1]["records"],
                             input=m["source"]["input_id"], weights=m["weights"], seconds=chain[-1]["seconds"]))
    assert len(chunks) == 3 and len(starts) == len(set(starts)) == 192
    data = {k:np.concatenate([s[k] for s in chunks]) for k in chunks[0]}
    data["id"] = np.concatenate([np.tile(np.arange(64)+64*i,len(panel.DATES)) for i in range(3)])
    return data, receipts, starts


def train(root):
    jobs = entries(ROOT/"v2b/labels", LABEL_REV)
    root = Path(root)
    root.mkdir(exist_ok=False, parents=True)
    index = {}
    for env in ("turb","jets"):
        for name in ("contrast","direct"):
            tag = f"{env}_{name}"
            clock = time.monotonic()
            x, sources, starts = gather(jobs,env,name,name=="contrast")
            if not all(np.isfinite(a).all() for a in x.values()):
                raise FloatingPointError("Invalid required label on "+tag)
            bank = dict(ridge=pred.fit_net(x["x"],x["u"],x["diff"]),
                        temporal=pred.fit_net(x["x"],x["u"],x["diff"],kind="nonlinear"),
                        short=pred.fit_net(x["x"],x["u"],x["direct"]),
                        tail=pred.fit_net(x["x"],x["u"],x["diff"]-x["direct"]))
            if name=="contrast":
                bank["value"] = pred.fit_value(x["tx"], x["free"]/x["left"][:,0], kind="quadratic")
            ids = {}
            for k,net in bank.items():
                path = root/f"{tag}_{k}.npz"
                np.savez(path, **net.state_dict())
                ids[k] = sha(path)
            index[tag] = dict(weights=ids, training=sources, starts=starts, training_seconds=time.monotonic()-clock)
            print(tag, len(x["x"]), round(index[tag]["training_seconds"],3), flush=True)
    (root/"models.json").write_text(json.dumps(index,indent=2,sort_keys=True,allow_nan=False)+"\n")


def head(root, tag, key, expected):
    path = Path(root)/f"{tag}_{key}.npz"
    assert sha(path) == expected
    with np.load(path,allow_pickle=False) as f:
        return (pred.load_value if key=="value" else pred.load_net)(dict(f))


def calibration(root):
    root = Path(root)
    jobs = entries(ROOT/"v2b/calib",LABEL_REV)
    index = read(root/"models.json")
    output = {}
    for tag,meta in index.items():
        x, sources, starts = gather(jobs,*tag.split("_"))
        assert not set(starts).intersection(meta["starts"])
        out = dict(calibration=sources, starts=starts, models=sha(root/"models.json"), estimates={})
        for name in ("ridge","temporal","tail"):
            model = head(root,tag,name,meta["weights"][name])
            estimate = model.predict(x["x"],x["u"])
            if name == "tail":
                estimate += x["direct"]
            adaptive = size(x["u"],x["left"])
            for mode, scale in (("size",adaptive), ("constant",None)):
                rule = pred.calibrate(x["diff"], estimate, x["id"], alpha=ALPHA, scale=scale)
                if not rule["finite"]:
                    rule["margin"] = None
                out["estimates"][name+"_"+mode] = rule
        output[tag] = out
        print(tag,{k:v["margin"] for k,v in out["estimates"].items()},flush=True)
    with (root/"calibration.json").open("x") as f:
        json.dump(output,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")


def restore(root, tag, device, calibrated=False):
    root = Path(root)
    manifest = read(root/"models.json")[tag]
    models = {k:head(root,tag,k,d).to(device) for k,d in manifest["weights"].items()}
    meta = dict(models=sha(root/"models.json"), weights=manifest["weights"])
    rule = {}
    if calibrated:
        info = read(root/"calibration.json")[tag]
        assert info["models"]==meta["models"]
        rule = {k:q["margin"] if q["finite"] else float("inf") for k,q in info["estimates"].items()}
        meta.update(calibration=sha(root/"calibration.json"))
    return models, rule, meta
