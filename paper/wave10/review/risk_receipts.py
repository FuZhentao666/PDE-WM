"""Pack the sealed study's numeric records only after the release receipt exists.

This reader does not import the training or simulation code. The 'verify'
command can run on a different machine from the one that executed the jobs.
"""
from __future__ import annotations
import argparse
import collections
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import zipfile

if __package__:
    from . import risk_block_audit as blocks, risk_registration as reg, risk_tables as rt
    from . import risk_inference as locked
else:
    import risk_block_audit as blocks, risk_registration as reg, risk_tables as rt
    import risk_inference as locked


def released(registration, summary):
    """Keep the independent release test ahead of all outcome reads."""
    reg.verify(registration, release=True)
    receipt = json.loads((registration/"release.json").read_bytes())
    path = summary/"blocks.jsonl.gz"
    rows = locked.read_rows(path)
    require = rt.require
    require(reg.digest([(r["job"], r["attempts"]) for r in rows]) ==
            receipt["proof"]["groups"]["examine"], "attempt history")
    expected = json.loads((registration/"examine.json").read_bytes())["jobs"]
    identities = json.loads((registration/"inputs.json").read_bytes())["claims"]
    blocks.bind(rows, expected, identities)
    saved = json.loads((summary/"inference.json").read_bytes())
    require(rt.sha(path) == saved["input_sha256"], "reduction digest")
    blocks.verify(rows, saved)
    return rows, saved


def store_starts(rows, folder, dest):
    """Reject stale files, links, repeated names and non-matching contents.

    Each payload is read once, verified in memory and written without changing
    the source bytes. ZIP metadata is fixed, including platform and timestamps.
    A failed archive is never accepted as evidence by the other readers.
    """
    plan = {}
    for r in rows:
        name = r["job"]
        rt.require(re.fullmatch(r"examine_\d{4}_[0-9a-f]{10}", name), "unexpected job name")
        key = name+".npz"
        rt.require(key not in plan, "repeated name")
        plan[key] = r["sha"]
    rt.require(plan and set(plan) == {p.name for p in folder.iterdir()}, "unexpected roster")
    with zipfile.ZipFile(dest, "x", allowZip64=True) as archive:
        for key, sha in sorted(plan.items()):
            src = folder/key
            rt.require(src.is_file() and not src.is_symlink(), "not a regular file")
            blob = src.read_bytes()
            rt.require(hashlib.sha256(blob).hexdigest() == sha, key+" content mismatch")
            info = zipfile.ZipInfo("starts/"+key)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, blob, compress_type=zipfile.ZIP_STORED)
    with zipfile.ZipFile(dest) as check:
        rt.require(len(check.infolist()) == len(rows) and check.testzip() is None, "damaged archive")
    return rt.sha(dest)


def agree(a, b, key="all"):
    if isinstance(a, dict):
        rt.require(a.keys() == b.keys(), key+" keys")
        for k in a:
            agree(a[k], b[k], key+"/"+k)
    elif isinstance(a, list):
        for j, (x, y) in enumerate(zip(a, b, strict=True)):
            agree(x, y, key+"/"+str(j))
    elif isinstance(a, float):
        rt.require(type(b) in (float, int) and math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-11), key)
    else:
        rt.require(type(a) is type(b) and a == b, key)


def resource_table(rows):
    """Per method family and card. No division by number of controller arms."""
    groups = collections.defaultdict(list)
    for r in rows:
        for i, a in enumerate(r["attempts"]):
            groups[(r["env"], r["kind"], a.get("card", "unknown"), i == len(r["attempts"])-1)].append(a)
    for (env, kind, card, final), items in sorted(groups.items()):
        seconds = [a.get("seconds") for a in items]
        known = [s for s in seconds if s is not None]
        start = [a["start"] for a in items if a.get("start") and a.get("end")]
        end = [a["end"] for a in items if a.get("start") and a.get("end")]
        dates = datetime.datetime.fromisoformat
        observed = [(dates(t)-dates(s)).total_seconds() for s, t in zip(start, end, strict=True)]
        if final:
            rt.require(len(known) == len(items) == len(observed) and
                       min(known) > 0 and min(observed) > 0, "missing job clock")
        yield dict(env=env, kind=kind, card=card, final=final, attempts=len(items),
                   recorded=len(known), worker_seconds=math.fsum(known), timed=len(observed),
                   start_to_end_seconds=math.fsum(observed), first=min(start, default=""),
                   last=max(end, default=""), peak_bytes=max((a.get("peak_bytes") or 0 for a in items)),
                   peak_reserved=max((a.get("peak_reserved") or 0 for a in items)))


def check(root, out):
    folder = root/"confirmation"
    rows, saved = released(root/"registration", folder)
    # Check all descriptive intervals as well as the eight decisions.
    replay = locked.inference(rows)
    replay["input_sha256"] = rt.sha(folder/"blocks.jsonl.gz")
    agree(saved, replay)
    table = list(resource_table(rows))
    rt.write_table(out/"resources.csv", table)
    print("Recalculated all estimates and eight decisions for", len(rows), "jobs")
    print("Successful worker hours", math.fsum(v["worker_seconds"] for v in table if v["final"])/3600,
          "extra attempts", sum(v["attempts"] for v in table if not v["final"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_subparsers(dest="mode", required=True)
    p = action.add_parser("pack")
    p.add_argument("registration", type=Path)
    p.add_argument("summary", type=Path)
    p.add_argument("zip", type=Path)
    v = action.add_parser("verify")
    v.add_argument("root", type=Path)
    v.add_argument("out", type=Path)
    op = cli.parse_args()
    if op.mode == "pack":
        rows, _ = released(op.registration, op.summary)
        print(store_starts(rows, op.summary/"starts", op.zip), op.zip)
    else:
        check(op.root, op.out)
