"""Export simulation-host geometry and the two frozen development models without pickle.

Run on the original calibration host. No independent record is accessed.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if (ROOT/"pde_wm").is_dir():
    sys.path.insert(0,str(ROOT))
from pde_wm import wave10_parity as parity, wave10_phase as ph
from pde_wm.wave10.load_filter import restore_observer


def store(out, name, state):
    np.savez_compressed(out/(name+".npz"),**{k:v.detach().numpy() for k,v in state.items()})


def export(out):
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=False)
    for env in ph.TASKS:
        model, info = restore_observer(env,42,42,"load_filter","forcing","cosine_grid","cpu")
        if info["state_id"] != ph.FROZEN_IDS[env]:
            raise ValueError("Wrong model")
        store(out,env+"_frozen",model.state_dict())
        for jet in ph.ACTUATORS:
            pde, ops, _, _ = parity.operators(env,jet,2,"cpu",True)
            if not torch.equal(model.response,ops["original"]):
                raise ValueError("Unexpected host operator")
            chosen = {k:ops[k] for k in ("H","native","forcing_span","full","original")}
            chosen["design"] = ph.harmonic_decoder(pde,ph.metadata(env))[0]
            store(out,f"{env}_j{jet}",chosen)
            if jet==0 and env=="turb":
                store(out,"jets",dict(curls=pde.ctrl_curls))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    export(ap.parse_args().out)
