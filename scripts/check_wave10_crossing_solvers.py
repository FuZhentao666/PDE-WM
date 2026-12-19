"""Exercise both implementations on fresh synthetic input, with study grid sizes."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper.wave10.review import crossing as independent
from pde_wm import wave10_crossing as cr, wave10_galerkin as spectral, wave10_veto as veto


def check():
    torch.set_num_threads(1)
    for env in veto.TASKS:
        for scheme in veto.SCHEMES:
            nu, t, substeps, k = independent.constants(env, scheme)
            n = veto.settings(env, scheme)["grid"]
            flow = spectral.FourierFlow(n, k, 1/nu, t/substeps)
            rng = torch.Generator().manual_seed(5521007)
            box = spectral.project(torch.randn(1, 4, 64, 64, generator=rng, dtype=torch.float64))
            fields = spectral.embed(box, n)
            fee = np.array([.0000013])
            target = np.stack([cr.costs(flow, fields, fee, substeps, *case)[0] for case in cr.CASES])
            record = (env+"_"+scheme, env, scheme, cr.compact(flow, fields)[0].numpy(), fee[0],
                      flow.energy(fields[0, :2])[0].numpy(), target)
            name, status = independent.exercise(record)
            spectral.require(status["entries"] == 60, "Nonfinite synthetic charges")
            print(name, status, flush=True)


if __name__ == "__main__":
    check()
