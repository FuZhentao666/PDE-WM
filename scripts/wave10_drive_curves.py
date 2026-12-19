"""Read the documented two-crossing example directly from the anonymous endpoint records."""
from __future__ import annotations

import io
import json
from pathlib import Path
import zipfile

import numpy as np


def witness(path):
    item = 181
    j, arm, start = 43, "contrast_veto", 43
    doc = json.loads((Path(path)/"manifest.json").read_bytes())
    cases = [doc["cases"].index([k, "exact"]) for k in ("V","VF")]
    meta = doc["records"][item]["binding"]["status"][arm]
    if not meta["strict"][start] or meta["first"][start]!=3:
        raise ValueError("Wrong first-excess example")
    with zipfile.ZipFile(Path(path)/"trials.zip") as z:
        with np.load(io.BytesIO(z.read(f"jobs/{item:03d}.npz")), allow_pickle=False) as data:
            if data["index"][j].tolist()!=[0,0,start] or not data["ok"][j] or data["period"][j]!=3:
                raise ValueError("Shifted example")
            trial = data["costs"][j,cases]
    gap = trial[:,1:]-trial[:,:1]
    scale = 1.e-9*max(1.,float(trial.max()))
    d = gap[1]-gap[0]
    peak = (gap[0,1]-gap[0,0])/(d[0]-d[1])
    zeros = -gap[0]/d
    if not (0 < zeros[0] < peak < zeros[1] < 1 and d[0]>0 and d[1]<0
            and (gap[0]+peak*d).min() > scale and (gap.min(1)<-2*scale).all()):
        raise ValueError("No clear interior crossing")
    return gap, scale, zeros, peak
