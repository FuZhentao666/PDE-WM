"""CPU bridge for released jump panels generated as prefixes of larger banks.

No default data directory, import-time I/O, model loading, or job scheduling.
The public interface is split_record(c, (bank, proof), records, summary),
followed by independent replay and a fixed first-16 audit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import scipy

if __package__:
    from . import risk_rkreplay as rr, risk_rkguard as guard
    from . import risk_rkcert as cert, risk_rkbound as bound
else:
    import risk_rkreplay as rr
    import risk_rkguard as guard
    import risk_rkcert as cert
    import risk_rkbound as bound

need = rr.need
PREFIX = 16


def split_record(c, bank_and_proof, records, summary):
    """Input is input_bank(c) *after* drawing the entire 256 x 500 bank.

    records is the original CPU tensor dictionary including the actual first
    action. Pass the unmodified job config, with n=256 on low and n=16 on fine.
    The returned source and outcome arrays are separate and no 16-start bank is
    regenerated. A failed input or outcome is never silently removed.
    """
    from pde_wm import wave10_veto as v
    from pde_wm.wave10.common import hashes, tensor_id
    need(c["stage"] == "jump" and c["env"] in ("turb", "jets")
         and c["scheme"] in ("low", "fine") and c["variant"] == "base"
         and c["proposal"] == "contrast", "Unsupported assignment")
    n = c["n"]
    need(c["bank_n"] == 256 and c["bank_horizon"] == 500 and c["horizon"] == 20
         and n == (256 if c["scheme"] == "low" else PREFIX), "Unexpected full-bank dimensions")
    bank, proof = bank_and_proof
    q = records
    need(proof == summary["source"] and proof["parent_shape"] == [256, 500]
         and proof["subset"] == [0, n, 20] and proof["parent_input_id"] == proof["input_id"]
         and proof["used_hashes"] == hashes(bank) and proof["seed"] == c["noise"],
         "Input proof mismatch")
    need(hashes(q) == summary["hashes_result"] and summary["solver"] == v.settings(c["env"], c["scheme"])
         and list(summary["fit"]) == list(c["refit"]), "Record, fit or solver mismatch")
    need(tuple(bank["drive"].shape) == (n, 20, 4) and bank["initial"].shape[0] == n
         and list(map(tensor_id, bank["initial"][:PREFIX])) == proof["projected"][:PREFIX],
         "Changed prefix states")
    need(tuple(q["action"].shape) == (n, 8) and tuple(q["pre_energy"].shape) == (12, 2, n)
         and tuple(q["energy"].shape) == (8, 4, 2, n), "Record dimensions")
    theta = bank["drive"][:PREFIX].cpu().numpy()
    times = np.arange(20)
    changed = np.max(abs(theta[:, 1:]-theta[:, :1]), axis=2) > .0001
    switch = np.argmax(changed, axis=1)+1
    source = {k: q[k][:PREFIX].cpu().numpy() for k in (
        "initial", "switch", "action", "component", "prior_delta", "pre_invalid", "fee", "pre_cost", "local")}
    source.update(seed_field=bank["initial"][:PREFIX].cpu().numpy(), jets=bank["jets"].cpu().numpy(),
                  pre_energy=q["pre_energy"][:, :, :PREFIX].cpu().numpy())
    np.testing.assert_array_equal(theta[:, 0], source["initial"])
    np.testing.assert_array_equal(switch, source["switch"])
    need(np.all((switch >= 7) & (switch <= 12)) and np.max(abs(source["action"])) < .300001,
         "Switch or charge outside domain")
    for i, s in enumerate(switch):
        np.testing.assert_array_equal(theta[i, times < s], np.tile(theta[i, 0], (s, 1)))
    outcome = {k: q[k][:PREFIX].cpu().numpy() for k in (
        "post_force", "actual", "alarm", "invalid", "sign", "component", "initial", "switch", "action")}
    outcome.update(rate=q["rate"][:, :PREFIX].cpu().numpy(), end_energy=q["energy"][0, :, :, :PREFIX].cpu().numpy())
    for i, s in enumerate(switch):
        np.testing.assert_array_equal(theta[i, s:s+8], np.tile(outcome["post_force"][i], (8, 1)))
    return source, outcome


def sources():
    return dict(replay=rr.sha(rr.__file__), cpu=rr.sha(rr.cpu.__file__), guard=rr.sha(guard.__file__),
                bound=rr.sha(bound.__file__), cert=rr.sha(cert.__file__), verify=rr.sha(__file__))


def prepare_released(folder, jobs, revision, blocks=32):
    """Accept an already released, receipt-checked sequence of jump trials."""
    import torch
    from pde_wm.wave10_risk_io import read, records
    from pde_wm.wave10_risk_panels import input_bank
    need(__debug__ and len(revision) == 40 and blocks > 0, "Explicit revision and assertions required")
    ordered = sorted(jobs, key=lambda item: (item[0]["fit"], item[0]["env"], item[0]["scheme"]))
    keys = [(c["env"], c["fit"], c["scheme"]) for c, _, _ in ordered]
    rows = {(e, j, s) for e in ("turb", "jets") for j in range(blocks) for s in ("low", "fine")}
    need(len(keys) == len(rows) and set(keys) == rows, "Incomplete or duplicate paired roster")
    for c, p, attempts in ordered:
        stamp = attempts[-1]
        need(stamp["state"] == "complete" and stamp["git"] == revision and read(p.parent/"config.json") == c
             and rr.sha(p/"records.pt") == stamp["records"] and rr.sha(p/"summary.json") == stamp["summary"],
             "Trial integrity failure")
    folder.mkdir(parents=True, exist_ok=False)
    for s in ("first", "multi", "flux"):
        (folder/s).mkdir()
    catalog, twins = [], {}
    for c, p, attempts in ordered:
        label = p.parent.name
        q, meta = records(p), read(p/"summary.json")
        bank = input_bank(c)
        source, outcome = split_record(c, bank, q, meta)
        info = dict(name=label, config=dict(c, n=PREFIX), parent_config=c, spec=meta["solver"],
                    original=attempts[-1]["records"], original_summary=attempts[-1]["summary"],
                    attempts=len(attempts), fit=meta["fit"], weights=meta["weights"],
                    inputs=meta["source"]["parent_input_id"])
        twin = (c["env"], c["fit"])
        key = dict(parent=info["inputs"], fit=info["fit"], weights=info["weights"],
                   starts=meta["source"]["starts"][:PREFIX],
                   projected=meta["source"]["projected"][:PREFIX])
        if twin not in twins:
            twins[twin] = key
        else:
            need(twins.pop(twin) == key, "Inconsistent grids or observer identity")
        rr.save(folder, label+"_source", source, info)
        rr.save(folder, label+"_outcome", outcome, info)
        catalog.append(info)
    need(not twins, "Missing paired source")
    details = dict(jobs=catalog, revision=revision, blocks=blocks, prefix=PREFIX, numpy=np.__version__,
                   torch=torch.__version__, scipy=scipy.__version__, python=sys.version, **sources())
    with (folder/"ledger.json").open("x", encoding="utf-8") as f:
        json.dump(details, f, sort_keys=True, indent=2, allow_nan=False)


def evaluate(folder, index, lo, hi):
    """One immutable chunk. Only the last pass opens the post-event file."""
    log = rr.ledger(folder)
    need(all(log[k] == v for k, v in sources().items()), "Source changed after preparation")
    job = log["jobs"][index]
    need(log["prefix"] == PREFIX and 0 <= lo < hi <= PREFIX, "Bad prefix range")
    part = rr.part(job["name"], lo, hi)
    for sub, run in (("", rr.reconstruct), ("first", guard.evaluate),
                     ("multi", cert.evaluate), ("flux", bound.evaluate)):
        out = folder/sub
        if (out/(part+".json")).exists():
            _, info = rr.load(out, part)
            need(info["index"] == index and info["lo"] == lo and info["hi"] == hi, "Resume mismatch")
        elif sub:
            run(folder, out, index, lo, hi)
        else:
            run(folder, index, lo, hi)
    actual, flux = rr.load(folder/"flux", part)
    for sub in ("first", "multi"):
        x, meta = rr.load(folder/sub, part)
        need(meta["source"] == flux["source"] and meta["job"] == flux["job"], "Pair drift")
        y = actual["observed"][:, 0] if sub == "first" else actual["observed"]
        test = x["path"]
        need(np.all((test[..., 0] <= y) & (y <= test[..., 1])), "Enclosure failed for "+part)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--released", type=Path, help="Already released full collection folder")
    action.add_argument("--chunks", type=int)
    action.add_argument("--part", type=int, nargs=3, metavar=("JOB", "LO", "HI"))
    parser.add_argument("--revision")
    parser.add_argument("--blocks", type=int, default=32)
    args = parser.parse_args()
    if args.released is not None:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        from pde_wm.wave10_risk_io import entries
        need(args.revision and len(args.revision) == 40, "Missing exact release revision")
        checked = entries(args.released, args.revision)
        jobs = [t for t in checked if t[0]["stage"] == "jump"]
        prepare_released(args.folder, jobs, args.revision, args.blocks)
    elif args.chunks:
        for line in rr.chunks(args.folder, args.chunks):
            print(*line)
    else:
        evaluate(args.folder, *args.part)


if __name__ == "__main__":
    main()
