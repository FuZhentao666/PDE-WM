"""Build a self-contained check of the prospective Jets failure study."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper.wave10.review import refits as audit
from scripts import export_wave10_precision as extract
from scripts.wave10_review_storage import write_arrays, write_packet

SOURCE = ROOT/"paper/wave10/review"
need = audit.need


def identities(iterable):
    return np.frombuffer(b"".join(bytes.fromhex(x) for x in iterable), dtype=np.uint8).reshape(-1, 32)


def pack(folder, history):
    from scripts.check_wave10_refit_inputs import reference as input_record
    from scripts.build_wave10_input_packet import digest
    earlier = extract.job.previous(history)
    data = {k: np.empty(shape, dtype=t) for k, (shape, t) in audit.DESIGN.items()}
    data["earlier"][:] = identities(sorted(earlier))
    n = 0
    for i, (jobs, arrays) in enumerate(extract.records(folder, history=history)):
        key = jobs[0]["configuration"]
        need(key["block"] == i and [key["ds"], key["seed"]] == audit.ASSIGNED[i], "Wrong matched pair")
        full = input_record(key["ds"], *jobs)
        data["receipts"][i] = np.frombuffer(bytes.fromhex(digest(full)), dtype=np.uint8)
        starts = jobs[0]["metrics"]["starts"]
        data["initial"][i] = identities(x for k in audit.SPLITS for x in starts[k])
        for k, v in arrays.items():
            data[k][i] = v
        n += 1
    need(n == 320, "Incomplete roster")
    return data


def read(folder, name):
    with (folder/(name+".csv")).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def reference(folder):
    ref = {}
    for name in ("policy", "paired"):
        for r in read(folder, name):
            k = (name, r["horizon"], r.get("arm", r.get("left")), r.get("right", ""), r["metric"])
            need(r["blocks"] == "320" and k not in ref, "Wrong statistical key")
            ref[k] = tuple(r[x] for x in ("mean", "ci_low", "ci_high"))
    def numbers(name):
        return [{k: v if k in ("arm", "alarm") else int(v) for k, v in r.items()} for r in read(folder, name)]
    grouped = [r for r in read(folder, "risk_blocks") if r["arm"] == "union" and r["horizon"] == "500"]
    need([[int(r[k]) for k in ("dataset", "training")] for r in grouped] == audit.ASSIGNED and
         [int(r["block"]) for r in grouped] == list(range(320)), "Missing union")
    validation = json.loads((folder/"validation.json").read_bytes())
    need(validation["bootstrap_seed"] == 20261217 and validation["bootstrap_draws"] == 20000 and
         validation["new_pairwise_tests"] == 0, "Changed resampling")
    return ref, dict(counts=numbers("counts"), first=numbers("first"),
                     per_block=[int(r["failure"]) for r in grouped], precision=validation["precision"])


def grouping(folder,history,original):
    from scripts import export_wave10_width as w, summarize_wave10_width as summary
    arrays={k:np.empty(sh,dtype=kind) for k,(sh,kind) in audit.WIDTH.items()}
    n=0
    for i,(row,values,when) in enumerate(w.records(folder,history=history)):
        need(row["configuration"]["block"]==i and row["parent_arrays"]==
             w.array_hash(extract.content({k:original[k] for k in extract.PLAN},i)),"Different parent")
        for k,v in w.encode(values,when).items():
            arrays[k][i]=v
        arrays["fingerprints"][i]=summary.fingerprints(row)
        n+=1
    need(n==320,"Incomplete panel width checks")
    return arrays,{k:list(read(folder,k)) for k in summary.TABLES}


def package(data, ref, risk, out, width=None):
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as td:
        folder = Path(td)/"data"
        folder.mkdir()
        write_arrays(folder/"panels.npz", data)
        if width is not None:
            write_arrays(folder/"width.npz",width[0])
            (folder/"width.json").write_bytes((json.dumps(width[1],sort_keys=True,allow_nan=False)+"\n").encode())
        audit.dump(folder/"reference.csv", ref)
        for src, dst in (("refits.py", "refits.py"), ("REFITS.md", "README.md")):
            (folder/dst).write_bytes((SOURCE/src).read_bytes().replace(b"\r\n", b"\n"))
        (folder/"risk.json").write_bytes((json.dumps(risk, sort_keys=True, indent=2)+"\n").encode())
        (folder/"inventory.json").write_bytes((json.dumps(audit.metadata(folder), sort_keys=True, indent=2)+"\n").encode())
        audit.main(folder)
        tmp = folder.parent/"packet.zip"
        write_packet(folder, tmp)
        with ZipFile(tmp) as z:
            need(z.testzip() is None and len(z.namelist()) == (6 if width is None else 8), "Missing reader or inputs")
        tmp.replace(out)
    print(out.name, out.stat().st_size, sha256(out.read_bytes()).hexdigest())


def build(results, out, history=None, *, with_width=False):
    folder = results/"wave10_archive/jets_precision"
    data = pack(folder, history if history is not None else folder.parent)
    extra=grouping(folder.parent/"panel_width",history,data) if with_width else None
    package(data, *reference(folder), out, extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT/"results")
    p.add_argument("--out", type=Path, default=ROOT/"output/review/refits-audit.zip")
    p.add_argument("--history", type=Path)
    p.add_argument("--with-width",action="store_true",help="Include the separate technical comparison")
    a = p.parse_args()
    build(a.results, a.out, a.history, with_width=a.with_width)
