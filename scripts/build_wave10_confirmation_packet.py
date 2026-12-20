"""Export the eight registered decisions with paired numeric inputs, without worker identifiers."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import build_wave10_decision_packet as safe
from scripts.wave10_review_storage import write_arrays, write_packet
from paper.wave10.review import confirmation_audit as reader, risk_start_audit as starts
from paper.wave10.review import risk_block_audit as blocks, risk_tables as rt
from paper.wave10.review import risk_inference as locked, risk_scorecheck as sc


def code():
    cross = safe.module("risk_block_audit.py").decode("utf8")
    header = cross[cross.index("TESTS="):cross.index("def load(")]
    impl = safe.select("block_audit", "finite blocks compare margins replicate quantiles probability lower endpoints interval verify")
    return {"independent.py": safe.ordinary("import math\nimport numpy as np\nimport risk_tables as rt\n\n"+header+impl),
            "registered.py": safe.module("risk_inference.py"),
            "risk_tables.py": safe.module("risk_tables.py"),
            "read.py": safe.module("confirmation_audit.py"),
            "README.md": safe.module("CONFIRMATION.md")}


def empty():
    return {k: np.zeros(shape, dtype=bool if k in ("bad", "plan_bad", "favorable", "priced") else float)
            for k, shape in reader.SHAPES.items()}


def material(root, archive):
    # Validate the whole release before extracting any subset. Rebuild the eight
    # decisions twice, on the original ledger and the smaller per-start file.
    rows, result = blocks.load(root)
    data = locked.index(rows)
    blocks.verify(rows, result)
    plan = json.loads((root/"registration"/"examine.json").read_bytes())["jobs"]
    names = {r["job"]: c for r, c in zip(rows, plan, strict=True)}
    x = empty()
    rt.require(reader.PREFIX == sc.PREFIX and reader.SCALAR == sc.PULSE[:5], "model labels")
    with ZipFile(archive) as folder:
        rt.require(len(folder.namelist()) == len(rows) and
                   set(folder.namelist()) == {"starts/"+r["job"]+".npz" for r in rows}, "incomplete start archive")
        for i, env in enumerate(locked.TASKS):
            for b in range(locked.N):
                for j, v in enumerate(locked.CONDITIONS):
                    for k, tag in enumerate(("checked", "raw")):
                        r = data[env,b,tag,v]
                        z = starts.archive(folder, r)
                        pos = i,b,j,k
                        for a, u in (("cost","cost"), ("zero","zero"), ("bad","invalid_numerator")):
                            x[a][pos] = z[u][-1,0] if k else z[u][-1]
                        x["probability"][pos] = z["prefix_prob"][1 if k else 3]
                        if not k:
                            x["favorable"][i,b,j] = z["prefix_favorable"]
                            if not i:
                                rt.require(names[r["job"]]["periods"] == [20, 50, 250], "pulse timestamp")
                                x["value"][b,j] = z["pulse_pred"][1,:5]
                                x["outcome"][b,j] = z["pulse_loss"][1]
                                x["spent"][b,j], x["saved"][b,j] = z["T1"][1,-1], z["S1"][1,-1]
                                age = z["first_invalid"]
                                x["priced"][b,j] = z["valid_branch"][1,-1] & ((age < 0) | (age > 50))
                if not i:
                    for a, (kind, method) in enumerate(reader.ARMS):
                        r = data[env,b,kind,"base"]
                        h = names[r["job"]]["arms"].index(method)
                        z = starts.archive(folder, r)
                        for field, label in (("cost", "cost"), ("zero", "zero"), ("bad", "invalid_numerator")):
                            x["plan_"+field][b,a] = z[label][-1,h]
    small, _ = reader.rebuild(x)
    blocks.verify(small, result)
    return x, result


def emit_checked(x, dest, reference=None):
    rt.require(dest.name.endswith(".zip") and not dest.exists(), "use a new ZIP")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as base:
        folder = Path(base)/"build"
        folder.mkdir()
        safe.emit(folder, code())
        write_arrays(folder/"values.npz", x)
        safe.emit(folder, {"SHA256SUMS": safe.checksums(folder)})
        packet = Path(base)/"packet.zip"
        write_packet(folder, packet)
        test = Path(base)/"unpacked"
        with ZipFile(packet) as z:
            rt.require(z.testzip() is None and not z.comment and all(not q.extra and not q.comment
                       and q.date_time[:3] == (2000,1,1) for q in z.infolist()), "packaging metadata")
            z.extractall(test)
        rt.require(safe.checksums(test) == safe.checksums(folder), "archive integrity")
        subprocess.run([sys.executable, "-B", "-I", "read.py", "--out", "../tables"], cwd=test, check=True)
        actual = json.loads((Path(base)/"tables"/"tests.json").read_bytes())
        reduced, _ = reader.rebuild(x)
        blocks.verify(reduced, actual)
        if reference is not None:
            blocks.verify(reduced, reference)
        with dest.open("xb") as f:
            f.write(packet.read_bytes())
    print(dest.name, dest.stat().st_size, rt.sha(dest))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT/"results"/"wave10_risk")
    cli.add_argument("--starts", type=Path, default=ROOT/"output"/"review"/"risk-starts.zip")
    cli.add_argument("--out", type=Path, default=ROOT/"output"/"review"/"paired-tests.zip")
    cfg = cli.parse_args()
    x, result = material(cfg.root, cfg.starts)
    emit_checked(x, cfg.out.resolve(), result)
