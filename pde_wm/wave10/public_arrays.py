"""Lossless storage for paired trajectories, independent of PyTorch and hardware.

Only the large confirmation ledger uses this encoding. Floating-point arrays
share an endian-explicit, byte-plane shuffled Base64 payload within each job.
Numeric failures are null. The reader reconstructs each original list. Gains
are implicit only if recomputation from the two costs is bit-identical.
"""
from __future__ import annotations

import base64
from copy import deepcopy

import numpy as np

FIELDS = ("raw_cost","zero_cost","state_cost","action_cost","gain")
FORMAT = "f32le-shuffle-v1"


def _rows(record):
    metrics=record["metrics"]
    if "rows" in metrics:
        yield from metrics["rows"].values()
    elif "by_horizon" in metrics:
        yield metrics


def gains(a):
    raw = np.asarray(a["raw_cost"],dtype="<f4")
    zero = np.asarray(a["zero_cost"],dtype="<f4")
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        x = (zero-raw)/np.maximum(zero,np.float32(1.e-6))*np.float32(100.)
    valid = (zero>0) & np.isfinite(zero) & np.isfinite(raw) & np.isfinite(x)
    return [v if good else None for v,good in zip(x.tolist(),valid.tolist())]


def unpack(record):
    if "trajectory_storage" not in record:
        return record
    info=record.pop("trajectory_storage")
    if info["format"]!=FORMAT:
        raise ValueError("Unknown public encoding")
    buf=base64.b64decode(info["bytes"],validate=True)
    values=np.frombuffer(buf,dtype=np.uint8).reshape(4,-1).T.copy().view("<f4").reshape(-1)
    if len(values)!=info["n"]:
        raise ValueError("Unexpected public vector size")
    for row in _rows(record):
        for group in row["by_horizon"].values():
            for name in FIELDS:
                k=group[name]
                if isinstance(k,list):
                    continue
                if k=="recompute" and name=="gain":
                    group[name]=gains(group)
                    continue
                if not isinstance(k,int) or k<0 or k+group["n"]>len(values):
                    raise ValueError("Damaged public vector descriptor")
                a=values[k:k+group["n"]].tolist()
                group[name]=[v if v==v else None for v in a]
    return record


def pack(record):
    """Return a storage copy. Explicitly reject any change in values or validity."""
    if "trajectory_storage" in record:
        raise ValueError("Already encoded")
    data=deepcopy(record)
    offsets={}
    buf=bytearray()
    for row in _rows(data):
        for group in row["by_horizon"].values():
            new={}
            for name in FIELDS:
                a=group[name]
                if len(a)!=group["n"]:
                    raise ValueError("Unbalanced vectors")
                if name=="gain" and gains(group)==a:
                    new[name]="recompute"
                    continue
                vec=np.asarray(a,dtype="<f4")
                if [v if v==v else None for v in vec.tolist()]!=a:
                    continue  # Already a higher precision number. Keep its JSON.
                raw=vec.tobytes()
                if raw not in offsets:
                    offsets[raw]=len(buf)//4
                    buf.extend(raw)
                new[name]=offsets[raw]
            group.update(new)
    if buf:
        payload=np.frombuffer(buf,dtype=np.uint8).reshape(-1,4).T.tobytes()
        data["trajectory_storage"] = dict(format=FORMAT,n=len(buf)//4,bytes=base64.b64encode(payload).decode())
        if unpack(deepcopy(data))!=record:
            raise ValueError("Public trajectory round trip failed")
    return data
