"""Replay assigned exact-tree pulses in an independent double-precision CPU solver."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np
from pde_wm import wave10_veto as v
from pde_wm.wave10_risk_io import ROOT, entries, records, read

CHECKER = Path(__file__).resolve().parents[1]/"paper/wave10/review/risk_impulse.py"


def prepare(c, trial, root):
    y = records(trial)
    n = c["n"]
    env, variant = c["env"], c["variant"]
    bank, proof = v.inputs(env, c["initial"], c["noise"], n, c["horizon"])
    assert proof == read(trial/"summary.json")["source"]
    spec = v.settings(env, c["scheme"])
    drive = bank["drive"][:, :16].clone()
    if variant == "weaker":
        drive *= .5
    if variant == "hold":
        drive = drive[:, :1].expand_as(drive)
    case = root/trial.parent.name
    np.savez_compressed(case.with_suffix(".npz"), initial=bank["initial"].numpy(), jets=bank["jets"].numpy(),
                        drive=drive.double().numpy(), controls=y["executed"][0].double().numpy(),
                        reference=y["paired"][:16,0].transpose(0,1).double().numpy(),
                        reynolds=spec["reynolds"]/(2 if variant == "damping" else 1),
                        transport=.75 if variant == "weak_transport" else 1.,
                        **{key:spec[key] for key in ("grid","cutoff","substeps","dt")})
    return case


def check(case):
    command = [sys.executable, "-I", str(CHECKER), str(case.with_suffix(".npz")), "--out", str(case)]
    return subprocess.run(command, check=False).returncode


def main(out, workers):
    jobs = entries(ROOT/"v1/exact", "cb2d199201c73b746f7089419114105e074a834d")
    out.mkdir(parents=True, exist_ok=False)
    cases = [prepare(c,trial,out) for c,trial,_ in jobs]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        codes = list(pool.map(check, cases))
    assert not any(codes), codes
    for case in cases:
        assert read(case/"summary.json")["complete"]
    print("Checked", len(cases), "paired pulse jobs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(args.out, args.workers)
