"""Check the anonymous review materials, including links between the two empirical archives."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

PACKS = ("supplement.zip", "crossing.zip", "inputs.zip", "example.zip")
FILES = (*PACKS, "README.md", "verify.py")
READERS = frozenset("""
primary paths replay seeds devices rotation distances refits charges field native
interventions feedback multiplicity completion majority ballots weights check_shear
horizons ratio transport earlier margins driven rollout windows preview flips joint
critical ordering contraction expansion two_step
""".split())
TASKS = ("jets", "turb")
GRIDS = ("low", "wide", "fine")
ARMS = ("contrast_veto", "oracle_veto")
FIELDS = {
    "path": ["cost", "fee", "immediate", "accepted"],
    "time": ["numerical", "physical", "latent", "first_worse", "first_trial_invalid"],
    "order": ["valid", "first", "crossings", "incoming", "untreated", "free", "paid",
              "positive", "new", "inherited", "external", "viscous", "defect"],
}


def need(test, reason):
    if not test:
        raise ValueError(reason)


def checksums(src):
    lines = []
    for name in sorted(FILES):
        p = src/name
        need(p.is_file() and not p.is_symlink(), "Missing or linked file "+name)
        lines.append(sha256(p.read_bytes()).hexdigest()+"  "+name+"\n")
    return "".join(lines).encode("ascii")


def unpack(package, dest):
    dest.mkdir()
    with ZipFile(package) as z:
        names = z.namelist()
        need(len(names) == len(set(names)), "Repeated member")
        for name in names:
            need(name.isascii() and name[0].isalpha() and
                 all(c.isalnum() or c in "._-" for c in name) and ".." not in name, "Invalid filename")
            with (dest/name).open("xb") as out:
                out.write(z.read(name))


def parent(package):
    with ZipFile(package) as z:
        doc = json.loads(z.read("inventory.json"))
        need(doc["solvers"] == list(GRIDS) and doc["prefixes"]["veto"] == [20, 50, 100, 200, 250, 500],
             "Unexpected history order")
        cols = doc["columns"]["veto"]
        need(cols["zero"]["path"] == ["cost", "fee"] and
             all(cols[k][key] == fields for k in ARMS for key, fields in FIELDS.items()), "History columns")
        blob = z.read("starts.npz")
        need(sha256(blob).hexdigest() == doc["sha256"]["starts.npz"], "Changed start histories")
    arrays = {}
    with np.load(BytesIO(blob), allow_pickle=False) as data:
        for task in TASKS:
            for arm in ("zero", *ARMS):
                for part in (("path",) if arm == "zero" else FIELDS):
                    x = data["_".join(("veto", task, arm, part))]
                    extra = (6,) if part == "path" else ()
                    need(x.shape == (32, 3, *extra, 64, len(cols[arm][part])), "History size")
                    arrays[task, arm, part] = x[:, :, -1] if extra else x
    return arrays


def match_block(histories, job, table, j):
    """Rebuild the four masks, then compare the first higher stage to the recorded branches."""
    task, grid, block = TASKS[j % 2], j//64, (j//2) % 32
    need((job["env"], job["scheme"], job["block"]) == (task, GRIDS[grid], block), "Block order")
    z = histories[task, "zero", "path"][block, grid, :, 0]
    first_count = strict_count = intact_count = offset = 0
    need(set(job["status"]) == set(ARMS), "Unexpected policy")
    for i, arm in enumerate(ARMS):
        cost, _, local, _ = histories[task, arm, "path"][block, grid].T
        numerical, _, _, worse, rejected = histories[task, arm, "time"][block, grid].T
        intact, first, _, incoming, untreated, free, paid = histories[task, arm, "order"][block, grid, :, :7].T
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            gain = (z-cost)/z*100.
        valid = ((numerical == -1) & (rejected == -1) & np.isfinite(local) &
                 np.isfinite(z) & (z > 0) & np.isfinite(gain))
        strict = valid & (local > 0) & (gain < 0) & (worse == -1)
        observed = job["status"][arm]
        expected = dict(valid=valid, strict=strict, first=first, intact=intact)
        need(set(observed) == set(expected), "Missing event flags")
        for k, v in expected.items():
            saved = np.asarray(observed[k])
            need(saved.dtype.kind == ("i" if k == "first" else "b") and np.array_equal(saved, v),
                 f"Eligibility disagreement at block {j}, {arm}, {k}")
        strict_count += int(strict.sum())
        first_count += int((first > 0).sum())
        intact_count += int(intact.sum())
        for timing, mask in enumerate((first > 0, intact == 1)):
            starts = np.flatnonzero(mask)
            ix = slice(offset, offset+len(starts))
            offset += len(starts)
            index = table["index"][ix]
            dates = first[starts] if timing == 0 else np.full(len(starts), 50)
            need(np.all(index[:, :2] == [i, timing]) and np.array_equal(index[:, 2], starts)
                 and np.array_equal(table["period"][ix], dates), "Missing start or displaced intervention")
            if timing == 0:
                a, b, c, d, e = table["reference"][ix].T
                selected = np.where(table["accepted"][ix], e, d)
                need(np.array_equal(np.column_stack((a-b, c, d, selected)),
                                    np.column_stack((incoming, untreated, free, paid))[starts]),
                     f"Original charges disagree at block {j}, {arm}")
    need(all(len(table[k]) == offset for k in ("index", "period", "reference", "accepted")), "Extra branch")
    return first_count, strict_count, intact_count


def link(history, dynamics):
    arrays = parent(history/"interventions-audit.zip")
    jobs = json.loads((dynamics/"inventory.json").read_bytes())["jobs"]
    need(len(jobs) == 192, "Missing assignment")
    counts = []
    with ZipFile(dynamics/"trials.zip") as z:
        for j, job in enumerate(jobs):
            blob = z.read(f"jobs/{j:03d}.npz")
            need(sha256(blob).hexdigest() == job["sha256"], "Mismatched intervention")
            with np.load(BytesIO(blob), allow_pickle=False) as data:
                a = {k: data[k] for k in ("index", "period", "reference", "accepted")}
            counts.append(match_block(arrays, job, a, j))
    first, strict, intact = map(sum, zip(*counts))
    return dict(policy_starts=len(jobs)*2*64, first_charges=first, strict=strict, period_50=intact)


def canonical(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def input_row(row, env, ds, receipt):
    need((row["env"], row["dataset"]) == (env, ds), "Wrong task or dataset order")
    sizes = {"train_100": 256 if env == "jets" else 400, "val_id": 64 if env == "turb" else 32,
             "test_id": 256, "test_ood": 256}
    if env != "ks":
        sizes["test_drift"] = 256
    need(row["sizes"] == sizes and set(sizes) == set(row["starts"]) == set(row["fields"]),
         "Incorrect split sizes")
    bank = row["bank"]
    need(set(bank) == {"initial", "mask", "forcing", "noise"} and
         bank["initial"] == row["starts"]["test_id"]["tensor"] and
         row["input_id"] == canonical(bank), "Test bank not linked to starting fields")
    need(len(row["teachers"]) == len(set(row["teachers"])) == 8 and canonical(row) == receipt,
         "Teacher streams or input receipt changed")
    return sizes


def match_inputs(base, extra, core, info, initial, receipts):
    """Link ordered split digests to evaluation records without drawing any random numbers."""
    datasets = [310017, 310019, 310031, 310043, 310049] + [511013+137*i for i in range(32)]
    roster = [(env, ds) for env in ("ks", "jets", "turb") for ds in datasets]
    keys = {f"{e}_{d}" for e, d in roster}
    need(len(base) == 111 and keys == set(core["banks"]) == set(core["receipts"]) and
         core["datasets"] == datasets[:5] and core["blocks"] == [[d, 601+2*i] for i,d in enumerate(datasets[5:])],
         "Incomplete primary input roster")
    starts = splits = 0
    for row, (env, ds) in zip(base, roster, strict=True):
        key = f"{env}_{ds}"
        sizes = input_row(row, env, ds, core["receipts"][key])
        need(row["input_id"] == core["banks"][key], "Wrong primary panel bank")
        starts += sum(sizes.values())
        splits += len(sizes)
    assigned = [[17150033+1103*i, 130019+37*i] for i in range(320)]
    ordered = ["train_100","val_id","test_id","test_ood","test_drift"]
    need(len(extra) == 320 and info["assignment"] == assigned and info["splits"] == ordered and
         initial.shape == (320, 1056, 32) and receipts.shape == (320, 32) and
         initial.dtype == receipts.dtype == np.uint8, "Incorrect additional input order")
    for i, row in enumerate(extra):
        sizes = input_row(row, "jets", assigned[i][0], receipts[i].tobytes().hex())
        need(sizes == info["sizes"], "Different refit splits")
        offset = 0
        for name in ordered:
            values = initial[i, offset:offset+sizes[name]]
            need(canonical([v.tobytes().hex() for v in values]) == row["starts"][name]["ordered"],
                 f"Starting fields changed at block {i}, split {name}")
            offset += sizes[name]
        starts += offset
        splits += len(sizes)
    all_inputs = [*base, *extra]
    banks = {r["input_id"] for r in all_inputs}
    teachers = {t for r in all_inputs for t in r["teachers"]}
    need((starts, splits, len(banks), len(teachers)) == (457504, 2118, 431, 3448),
         "Missing or repeated input identities")
    return dict(evaluation_banks=len(banks), teacher_streams=len(teachers), input_splits=splits,
                start_records=starts, ordered_refit_starts=int(initial.shape[0]*initial.shape[1]))


def link_inputs(main, inputs):
    with ZipFile(inputs) as z:
        base = json.loads(z.read("inputs.json"))
        extra = json.loads(z.read("refits.json"))
    with ZipFile(main/"primary-audit.zip") as z:
        core = json.loads(z.read("inventory.json"))
    with ZipFile(main/"refits-audit.zip") as z:
        info = json.loads(z.read("inventory.json"))
        data = z.read("panels.npz")
        need(sha256(data).hexdigest() == info["sha256"]["panels.npz"], "Changed refit package")
    with np.load(BytesIO(data), allow_pickle=False) as raw:
        return match_inputs(base, extra, core, info, raw["initial"], raw["receipts"])


def verify(src, out, workers=1, quick=False):
    need(workers >= 1, "Use at least one worker")
    sums = checksums(src)
    need(sums == (src/"SHA256SUMS").read_bytes(), "File checksum disagreement")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cmd = [sys.executable, "-I", "-B", "-X", "utf8"]
    env = {**os.environ, **{k:"1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}}
    with TemporaryDirectory() as d:
        tmp = Path(d)
        main, dynamics = tmp/"main", tmp/"physics"
        unpack(src/"supplement.zip", main)
        unpack(src/"crossing.zip", dynamics)
        report = link(main, dynamics)
        print("Matched intervention schedules", report, flush=True)
        report["inputs"] = link_inputs(main, src/"inputs.zip")
        print("Matched evaluation inputs", report["inputs"], flush=True)
        args = ["--only", "primary"] if quick else []
        subprocess.run([*cmd, main/"audit.py", "--out", out/"tables", *args], cwd=tmp, env=env, check=True)
        core = json.loads((out/"tables/verified.json").read_bytes())
        need(core["partial"] is False and core["complete_run"] is (not quick), "Partial data")
        need((out/"tables/FINDINGS.md").is_file(), "Missing reading guide")
        if quick:
            need(set(core["checks"]) == {"primary"}, "Short run coverage")
        else:
            need(set(core["checks"]) == READERS and core["linked_votes"] == 6112 and
                 core["paired_stream_votes"] == 1728 and core["paired_device_votes"] == 480,
                 "Incomplete vote checks")
            subprocess.run([*cmd, dynamics/"crossing.py", "--out", out/"physics.json", "--workers", str(workers)],
                           cwd=tmp, env=env, check=True)
            physics = json.loads((out/"physics.json").read_bytes())
            need(physics["intervals"] == 15552 and physics["posthoc"] == 3384, "Missing physical comparisons")
            report.update(intervals=physics["intervals"], posthoc=physics["posthoc"], examples=len(physics["physical_replay"]))
    report.update(complete=not quick, readers=len(core["checks"]), manifest=sha256(sums).hexdigest())
    with (out/"result.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, sort_keys=True, indent=2)
        f.write("\n")
    print("Final checks", report, flush=True)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=1, help="Processes for physical integrations")
    cli.add_argument("--out", type=Path, required=True, help="New output directory")
    cli.add_argument("--quick", action="store_true", help="Only checksums, input and schedule links and primary results")
    args = cli.parse_args()
    verify(Path(__file__).resolve().parent, args.out, args.workers, args.quick)
