"""Localize platform discrepancies in the six original technical CPU replays."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import json
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import replay_wave10_actuation as initial
from scripts.wave10_report_tables import require

ARCHIVE = ROOT/"results/wave10_archive/actuation"
N, H = 256, 500
MASKS = ("original_alarm", "host_alarm", "original_invalid", "host_invalid",
         "field_changed", "field_different_class", "field_1e6", "field_1e3", "field_1pct")
ACTIONS = ("command_changed", "command_class", "command_1e6", "command_1e3")


def classify(left, right, actions=False):
    """Finite scale max(1,|original|) for fields, absolute differences for commands."""
    require(left.shape == right.shape and left.ndim == (3 if actions else 2), "Incompatible values")
    x = np.asarray(left, dtype=float)
    y = np.asarray(right, dtype=float)
    same = (x == y) | (np.isnan(x) & np.isnan(y))
    finite = np.isfinite(x) & np.isfinite(y)
    err = np.abs(np.subtract(x, y, out=np.zeros_like(x), where=finite))
    if actions:
        return np.stack(((~same).any(-1), (~same & ~finite).any(-1),
                         (err > 1.e-6).any(-1), (err > 1.e-3).any(-1)))
    delta = np.divide(err, np.maximum(1., np.abs(x)), out=np.zeros_like(x), where=finite)
    return np.stack((~same, ~same & ~finite, delta > 1.e-6, delta > 1.e-3, delta > .01))


def masks(original, host):
    def mark(data):
        return data["physical_flag"].numpy(), ~np.isfinite(data["cumulative"].numpy())
    alarm0, invalid0 = mark(original)
    alarm1, invalid1 = mark(host)
    return np.concatenate((np.stack((alarm0, alarm1, invalid0, invalid1)),
                           classify(original["field"].numpy(), host["field"].numpy())), axis=0)


def validate_bits(row, spec, parent):
    m, c = row["fields"], row["commands"]
    require(m.shape == (len(MASKS), len(spec["names"]), N, H) and
            c.shape == (len(ACTIONS), len(spec["active"]), N, H) and
            m.dtype == c.dtype == np.dtype(bool), "Wrong coverage")
    telemetry = parent["plant"]
    require(int((m[0] != m[1]).sum()) == telemetry["physical_flag"]["different"] and
            int(m[4].sum()) == telemetry["field"]["different"] and
            int(m[5].sum()) == telemetry["field"]["class_changed"] and
            np.all(~m[2:4] | m[:2]) and np.all(~m[5] | m[4]) and
            np.all(~m[6] | m[4]) and np.all(~m[7] | m[6]) and np.all(~m[8] | m[7]),
            "Different plant events from original technical replay")
    require(np.all(~c[1] | c[0]) and np.all(~c[2] | c[0]) and np.all(~c[3] | c[2]),
            "Inconsistent command counts")
    for i, arm in enumerate(sorted(spec["active"])):
        d = parent["controls"][arm]["native"]
        target = (d["finite_different"]+d["nonfinite_different"], d["class_changed"],
                  d["over_1e6"], d["over_1e3"])
        require(np.array_equal(c[:, i].sum(axis=(1, 2)), target), "Command discrepancy changed")


def pilot(spec, parent, private):
    import torch
    from pde_wm.wave10.common import environment, tensor_id
    from pde_wm.wave10_policy_audit import commands, delayed, differences
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(parent["platform"] == "cpu" and parent["job_id"] == initial.digest(spec),
            "Expected the corresponding CPU pilot")
    t, bank, idx, params = initial.check_files(spec, private)
    pde = environment(bank["meta"])
    require((pde.dt, pde.substeps) == (bank["dt"], bank["substeps"]), "Integrator changed")
    noise = initial.incoming_noise(bank["noise"], N, H, len(idx))
    samples, host = initial.play(pde, bank["initial"], t["action"], bank["forcing"], noise, idx,
                                 [v["index"] for v in spec["active"].values()])
    for field in initial.PANEL_FIELDS:
        require(initial.comparison(host[field], t[field]) == parent["plant"][field],
                "Repeated pilot differs for "+field)
    decisions = []
    for arm in sorted(spec["active"]):
        k = spec["active"][arm]["index"]
        original = t["action"][k*N:(k+1)*N]
        recorded = parent["controls"][arm]
        incoming = samples[k]
        predicted = commands(params[arm], arm, incoming, delayed(original.transpose(0, 1)), spec["scale"], wide=False)
        require(tensor_id(incoming) == recorded["sparse_id"] and
                tensor_id(predicted.transpose(0, 1)) == recorded["action_id"] and
                differences(predicted, original.transpose(0, 1)) == recorded["native"],
                "Repeated host decisions differ")
        decisions.append(classify(original.numpy(), predicted.transpose(0, 1).numpy(), actions=True))
    row = dict(fields=masks(t, host).reshape(len(MASKS), len(spec["names"]), N, H),
               commands=np.stack(decisions, axis=1))
    validate_bits(row, spec, parent)
    return row


def pack(path, row, spec, parent):
    path.parent.mkdir(exist_ok=True, parents=True)
    require(not path.exists(), "Refusing to overwrite pilot masks")
    raw = {k: np.packbits(x, axis=-1, bitorder="little") for k, x in row.items()}
    from scripts.wave10_review_storage import write_arrays
    raw.update(job=np.array(initial.digest(spec), dtype="S64"),
               pilot=np.array(initial.digest(parent), dtype="S64"))
    write_arrays(path, raw)


def run(root, private, dest, index):
    import torch
    jobs = json.loads((root/"roster.json").read_bytes())
    require(initial.digest(jobs) == initial.ROSTER_SHA and 0 <= index < 6, "Wrong assignment")
    spec = jobs[index]
    parent = json.loads((root/"replay"/(spec["task"]+".json")).read_bytes())
    print("Replaying", index, spec["task"], flush=True)
    t = time.monotonic()
    with torch.no_grad():
        row = pilot(spec, parent, private)
    pack(dest/f"pilot{index}.npz", row, spec, parent)
    print("Bound to pilot", index, round(time.monotonic()-t, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", required=True, type=Path)
    p.add_argument("--private", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--index", type=int, required=True)
    args = p.parse_args()
    run(args.host, args.private, args.out, args.index)
