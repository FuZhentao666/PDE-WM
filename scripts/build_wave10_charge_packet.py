"""Assemble anonymous prefix and alarm arrays for the paired pulse selectors."""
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
from paper.wave10.review import charges as audit
from scripts import export_wave10_charge as export
from scripts.wave10_review_storage import write_arrays, write_packet

SOURCE = ROOT/"paper/wave10/review"


def pack_records(records):
    arrays = {k: np.zeros(s, dtype={"alarms": "<i2", "identity": "u1"}.get(k, "<f8"))
              for k, s in audit.SHAPES.items()}
    seen, origins = set(), {}
    for r in records:
        c, m = r["configuration"], r["metrics"]
        b = c["block"]
        task, j = audit.TASKS.index(c["env"]), audit.SCHEMES.index(c["scheme"])
        loc = task, b, j
        audit.need(0 <= b < 32 and loc not in seen and audit.BLOCKS[b] == [
                   c[k] for k in ("train_ds", "seed", "ds", "evaluation")], "Misassigned fit")
        seen.add(loc)
        identity = np.array([[list(bytes.fromhex(v)) for v in r[k]] for k in ("starts", "projected")],
                            dtype=np.uint8)
        audit.need(identity.shape == (2, 16, 32), "Missing input hashes")
        key = m["input_id"], identity.tobytes()
        audit.need(origins.setdefault((task, b), key) == key, "Solver pair mismatch")
        arrays["identity"][task, b] = identity
        arrays["initial"][loc] = m["initial"]
        audit.need(set(m["rows"]) == set(audit.ARMS), "Unexpected treatment")
        for i, name in enumerate(audit.ARMS):
            item = m["rows"][name]
            arrays["alarms"][loc+(i,)] = np.column_stack([item[k] for k in audit.ALARMS])
            fields = audit.COLUMNS if i else ("cost",)
            for t, h in enumerate(audit.ENDS):
                row = item["by_horizon"][str(h)]
                audit.need(set(row) == set(fields), "Wrong fields")
                arrays["prefixes"][loc+(i, t)][:, :len(fields)] = np.column_stack([row[k] for k in fields])
    audit.need(len(seen) == 192, "Missing panel")
    return arrays


def reference(folder):
    ref = {}
    for table in ("policy", "preview", "agreement", "paired"):
        with (folder/(table+".csv")).open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                k = (table, r["env"], r.get("scheme", ""), r["horizon"], r.get("arm", r.get("left")),
                     r.get("right", ""), r["metric"])
                audit.need(k not in ref and r["blocks"] == "32", "Inconsistent block roster")
                ref[k] = tuple(r[x] for x in ("mean", "ci_low", "ci_high"))
    return ref


def package(arrays, ref, out, match_path=None):
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as scratch:
        folder = Path(scratch)/"data"
        folder.mkdir()
        write_arrays(folder/"panel.npz", arrays)
        audit.dump(folder/"reference.csv", ref)
        for src, target in (("charges.py", "charges.py"), ("CHARGES.md", "README.md")):
            (folder/target).write_bytes((SOURCE/src).read_bytes().replace(b"\r\n", b"\n"))
        (folder/"inventory.json").write_bytes((json.dumps(audit.metadata(folder), sort_keys=True, indent=2)+"\n").encode())
        matches = audit.main(folder)
        if match_path is not None:
            with match_path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                audit.need(reader.fieldnames == list(matches[0]) and
                           list(reader) == [{k: str(x) for k, x in v.items()} for v in matches],
                           "Reversal order or membership changed")
        tmp = folder.parent/"packed.zip"
        write_packet(folder, tmp)
        with ZipFile(tmp) as z:
            audit.need(z.testzip() is None and len(z.namelist()) == 5, "Incomplete archive")
        tmp.replace(out)
    print(out.name, out.stat().st_size, sha256(out.read_bytes()).hexdigest())


def build(results, out):
    folder = results/"wave10_archive/charge"
    data = pack_records(export.records(folder))
    package(data, reference(folder), out, folder/"matching.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT/"results")
    p.add_argument("--out", type=Path, default=ROOT/"output/review/charges-audit.zip")
    a = p.parse_args()
    build(a.results, a.out)
