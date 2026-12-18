"""Block assignment and input audit. The only simulator sample uses development reset IDs."""
from collections import Counter
import json
import math

import pytest
import torch

from pde_wm import wave10_cg_blocks as ex
from pde_wm.wave10 import common



def test_grid_and_critical_value():
    rows = [c for stage in ex.STAGES for c in ex.recipes(stage)]
    assert len({r["experiment_id"] for r in rows}) == len(rows) == 2112
    assert Counter(r["device"] for r in rows) == {"cuda": 288, "cpu": 1824}
    assert Counter(r["stage"] for r in rows) == {
        "prepare": 96, "train": 480, "observer": 288, "fir": 96, "eval": 1152}
    assert all(c["device"] == "cpu" for c in ex.recipes("eval"))
    assert set(ex.ARMS) == set(ex.previous.ARMS) | {"half.fir"}
    assert ex.COMPARISONS[:3] == ex.previous.PRIMARY and ex.FAMILY == 54
    p = lambda w: 54 * sum(math.comb(32, i) for i in range(w, 33)) / 2**32
    assert p(26) < .05 < p(25)
    assert all(c["plan_id"] == rows[0]["plan_id"] for c in rows)
    assert {r["preregistration"] for r in rows} == {ex.previous.lf_digest(ex.DOCUMENT)}


def example():
    old, banks = {}, {}
    n = sum(192+m for _, m in ex.PRIOR)
    key = ex.ident(ex.design())
    for e in ex.cg.ENV_IDS:
        old[e] = {k: [f"past{i}" for i in range(n)] for k in ("f32", "f64")}
        for d, _ in ex.BLOCKS:
            b = dict(plan_id=key, meta=dict(env=ex.ENVS[e]), dataset_seed=d, anchor_id=ex.ident({}),
                     anchor={}, split_sizes=[160, 32, 256], initial_ids={}, initial_ids_f32={})
            for name, split, size in [("train", "train", 160), ("validation", "val", 32), ("test", "test", 256)]:
                seeds, _, noise = ex.cg._seeds(e, d, split, size)
                b[name] = dict(reset_seeds=ex.tensor_id(seeds), noise=f"mock{noise}")
                b["initial_ids"][name] = [str(v) for v in seeds.tolist()]
                b["initial_ids_f32"][name] = [str(v) for v in seeds.tolist()]
            b.update(evaluation_seed=noise, pairing={"reset_seeds": b["test"]["reset_seeds"]})
            banks[f"{e}_{d}"] = b
    return old, banks


def test_exact_split_and_stream_eligibility():
    old, banks = example()
    r = ex.eligible(old, banks)
    assert r["fresh"] == 43008 and r["resets"] == 47808 and r["distinct_split_noise"] == 288
    a, b = list(banks.values())[:2]
    a["test"]["noise"] = b["test"]["noise"]
    with pytest.raises(ValueError, match="noise"):
        ex.eligible(old, banks)


@pytest.mark.parametrize("field", ["initial_ids", "initial_ids_f32"])
def test_reset_overlap_rejected(field):
    old, banks = example()
    bank = next(iter(banks.values()))
    bank[field]["test"][29] = "past2"
    with pytest.raises(ValueError, match="Repeated"):
        ex.eligible(old, banks)


def test_official_fir_smoke(tmp_path, monkeypatch):
    pytest.importorskip("controlgym")
    torch.set_num_threads(1)
    monkeypatch.setattr(common, "ROOT", tmp_path/"runs")
    monkeypatch.setattr(common, "DATA", tmp_path/"data")
    monkeypatch.setattr(ex.cg, "TRAIN_SIZE", 12)
    monkeypatch.setattr(ex.cg, "VAL_SIZE", 2)
    monkeypatch.setattr(ex, "N", 2)
    monkeypatch.setattr(ex, "BLOCKS", ((ex.cg.DATA_SEED, 101),))

    def trial(stage, arm=None, method=None):
        c = next(r for r in ex.recipes(stage) if r["env"] == "cg_ac" and (arm is None or r.get("arm") == arm)
                 and (method is None or method == r["method"]))
        out = tmp_path/c["experiment_id"]
        out.mkdir()
        approval = None if stage == "prepare" else ex.ident(ex.checked_pack(c["env"], c["ds"])["info"])
        receipt = ex.run(out, c, approval)
        record = json.loads((out/"batch.json").read_text(encoding="utf-8"))
        assert ex.ident(record) == receipt["canonical_sha256"]
        return record

    prepared = trial("prepare")
    fit = trial("fir")
    obs = trial("eval", "half.fir")
    assert obs["observer_id"] == fit["training"]["state_id"]
    assert obs["pairing"] == prepared["protocol_info"]["pairing"]
    assert obs["output_space"] == "p" and obs["by_horizon"]["20"]["relative_l2"] == [None, None]
    trial("train", method="linear")
    linear = trial("eval", "half.adaptive_linear")
    assert obs["pair_id"] == linear["pair_id"] and obs["sensor"] == linear["sensor"]
    assert obs["by_horizon"]["100"]["zero_cost"] == linear["by_horizon"]["100"]["zero_cost"]
    assert obs["action_sha256"] != linear["action_sha256"]
