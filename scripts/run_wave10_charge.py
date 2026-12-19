"""Lock input banks and schedule every cumulative and separate comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_wave10_orchestrator as runner, run_wave10_veto as parent
from scripts import run_wave10_return as feedback
from pde_wm import wave10_charge as study
from pde_wm.wave10.common import ident
from pde_wm.wave10_galerkin import require

DOC = ROOT/"docs/WAVE10_CHARGE_PROTOCOL.md"
PIN = parent.LOCKS/"charge_lock.json"
BASE, CORE = runner.HERE, runner.source
PREFLIGHT = study.STUDY/"preflight.json"


def source():
    original = runner.HERE
    try:
        runner.HERE = Path(__file__).resolve()
        meta = CORE()
    finally:
        runner.HERE = original
    h = hashlib.sha256(meta["source_sha256"].encode())
    for f in (BASE, DOC, Path(parent.__file__).resolve(), parent.DOC, parent.PIN,
              Path(feedback.__file__).resolve(), feedback.PIN_FILE,
              ROOT/"pde_wm/wave10_charge.py", ROOT/"pde_wm/wave10_margin.py",
              ROOT/"pde_wm/wave10_veto.py", ROOT/"pde_wm/wave10_galerkin.py"):
        h.update(f.relative_to(ROOT).as_posix().encode()+b"\0"+parent.digest(f).encode())
    return dict(meta, source_sha256=h.hexdigest())


def tasks():
    protocol = parent.digest(DOC)
    # Keep the six pilot indices at the start of this list. Then run the
    # most expensive remaining settings first to avoid a long final shard.
    for pilot in (True, False):
        for scheme in (("low", "wide", "fine") if pilot else ("fine", "wide", "low")):
            for i, (dataset, label, ds, seed) in enumerate(study.BLOCKS):
                if (i == 0) != pilot:
                    continue
                for env in study.source.TASKS:
                    cfg = dict(kind="charge", env=env, ds=ds, seed=label, train_ds=dataset,
                               evaluation=seed, device="cuda", n=study.N, horizon=study.H,
                               scheme=scheme, physics=study.source.settings(env, scheme),
                               sensors="default", cohort="separate_charge", block=i,
                               arms=list(study.LABELS), fractions=list(study.SCALES),
                               preview=list(study.LENGTHS), protocol=protocol,
                               hypothesis="Do separate charge checks prevent a loss under replanning?")
                    yield dict(**cfg, experiment_id=f"charge_{env}_{ds}_{scheme}_"+ident(cfg)[:16])


def pins():
    jobs = list(tasks())
    require(len(jobs) == len(set(c["experiment_id"] for c in jobs)) == 192, "Unexpected panel")
    return dict(**source(), jobs=len(jobs), veto_sha256=parent.digest(parent.PIN),
                return_sha256=parent.digest(feedback.PIN_FILE), protocol_sha256=parent.digest(DOC),
                config_sha256=ident(jobs))


def verify_pins():
    require(PIN.is_file() and runner.read(PIN) == pins(), "Missing or changed charge pin")


def prior():
    from pde_wm.wave10_return_study import STUDY as previous
    old = {}
    for name, folder, lock in (("veto", study.source.STUDY, parent.PIN),
                               ("return", previous, feedback.PIN_FILE)):
        doc = runner.read(folder/"preflight.json")
        key = doc.pop("sha256")
        require(key == ident(doc) and doc["publication"] == runner.read(lock) and len(doc["banks"]) == 64,
                "Incorrect parent or historical start roster")
        old[name] = dict(**doc, sha256=key)
    parent.validate(old["veto"])
    return old


def validate(data, old):
    require(data["publication"] == runner.read(PIN) and
            data["parents"] == {k: v["sha256"] for k, v in old.items()}, "Unbound input ledger")
    banks = data["banks"]
    keys = {f"{e}_{d}" for e in study.source.TASKS for _, _, d, _ in study.BLOCKS}
    require(set(banks) == keys, "Missing charge bank")
    for env in study.source.TASKS:
        seen, projected = set(), set()
        for prev in old.values():
            seen.update(prev["earlier"][env])
            earlier = [v for k, v in prev["banks"].items() if k.startswith(env+"_")]
            require(len(earlier) == 32, "Missing parent task")
            for rec in earlier:
                seen.update(rec["starts"])
                projected.update(rec.get("projected", ()))
        for block, anchor in zip(study.BLOCKS, study.source.BLOCKS, strict=True):
            ref = old["veto"]["banks"][f"{env}_{anchor[2]}"]
            r = banks[f"{env}_{block[2]}"]
            require(block[:2] == anchor[:2] and r["sources"] == ref["sources"] and r["seed"] == block[3]
                    and set(r["inputs"]) == set(ref["inputs"]) and ident(r["inputs"]) == r["input_id"],
                    "Frozen proposal, evaluation or fingerprint changed")
            for k, pool in (("starts", seen), ("projected", projected)):
                values = r[k]
                require(len(values) == len(set(values)) == study.N and not pool.intersection(values),
                        "Start overlap in "+env)
                pool.update(values)


def preflight():
    import torch
    torch.set_num_threads(1)
    old = prior()
    evidence = {}
    for d, t, ds, seed in study.BLOCKS:
        for env in study.source.TASKS:
            _, sources = study.source.controllers(env, d, t, "cpu")
            _, raw = study.source.inputs(env, ds, seed, n=study.N)
            evidence[f"{env}_{ds}"] = dict(**raw, sources=sources)
    doc = dict(publication=pins(), parents={k: v["sha256"] for k, v in old.items()}, banks=evidence)
    validate(doc, old)
    saved = dict(**doc, sha256=ident(doc))
    if PREFLIGHT.exists():
        require(saved == runner.read(PREFLIGHT), "Preflight changed")
    else:
        study.STUDY.mkdir(parents=True, exist_ok=True)
        runner.dump(PREFLIGHT, saved)
    print("Verified", len(evidence), "banks", len(evidence)*study.N, "new starts", saved["sha256"])


def banks():
    data = runner.read(PREFLIGHT)
    digest = data.pop("sha256")
    require(digest == ident(data), "Charge certificate changed")
    validate(data, prior())
    return data["banks"]


def worker(c, out):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify_pins()
    require(c in list(tasks()), "Unassigned job")
    proof = banks()[f"{c['env']}_{c['ds']}"]
    runner.dump(out/"metrics.json", study.run(out, c, proof))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--cards", type=int, nargs="+")
    p.add_argument("--stall", type=int, default=21600)
    p.add_argument("--retries", type=int, default=0)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--pins", action="store_true")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    if a.worker:
        return worker(runner.read(a.worker), a.out)
    if a.pins:
        return print(json.dumps(pins(), indent=2))
    jobs = list(tasks())
    if a.plan:
        return print(json.dumps(jobs, indent=2))
    verify_pins()
    if a.preflight:
        return preflight()
    banks()
    require(a.cards and min(a.cards) >= 0 and len(set(a.cards)) == len(a.cards), "Need distinct cards")
    a.slots = len(a.cards)
    runner.HERE = Path(__file__).resolve()
    runner.JOBS = study.STUDY/"jobs"
    runner.source = source
    if a.pilot:
        jobs = jobs[:6]
    else:
        for c in jobs[:6]:
            r = runner.read(runner.JOBS/c["experiment_id"]/"status.json")
            require(r["status"] == "complete" and r["configuration"] == c
                    and all(r[k] == v for k, v in source().items()), "Unverified charge pilot")
    print(runner.timestamp(), runner.NODE, len(jobs), flush=True)
    if runner.dispatch(jobs, a):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
