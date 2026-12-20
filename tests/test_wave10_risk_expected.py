"""Only invented CPU tensors. No panel, observer, sampler or result files."""
import copy
import itertools
import json

import pytest
import torch

from pde_wm.wave10.common import hashes, ident, tensor_id
from pde_wm.wave10_risk_expected import expected, verify


MODES = ("base", "weaker", "phase_hold", "amp_hold", "phase_slow", "mix_shift", "mix_hidden")
N, H = 4, 11


def _numbers(*shape):
    return torch.arange(torch.Size(shape).numel(), dtype=torch.float64).reshape(shape)


def _invented(env="turb"):
    grid = [0, 21, 42, 63] if env == "turb" else [0, 12, 25, 37, 50, 63]
    m = len(grid)**2
    raw = _numbers(N, 1, 64, 64).float()
    phase = _numbers(N, H, 3) / 47
    u, v, a = phase.unbind(-1)
    drive = (a[..., None] + .5) * torch.stack((u.cos(), u.sin(), v.sin(), v.cos()), -1)
    z = _numbers(N, 43, 22)
    w = _numbers(8, 43, 22)
    bank = dict(initial=torch.complex(z, -z), jets=torch.complex(w-7, w+12),
                original_readout=_numbers(4096, 8).float()/137, drive=drive,
                noise=_numbers(N, H+1, m).float()/1703,
                sites=torch.tensor(list(itertools.product(grid, repeat=2))))
    ids = hashes(dict(bank, raw_initial=raw, forcing=phase))
    proof = dict(inputs=ids, seed=23, input_id=ident(ids), starts=list(map(tensor_id, raw)),
                 projected=list(map(tensor_id, bank["initial"])))
    return bank, proof


def _job(mode="mix_hidden", env="turb", scheme="fine", n=3, h=8):
    c = dict(variant=mode, env=env, scheme=scheme, n=n, bank_n=N, horizon=h,
             bank_horizon=H, noise=23, initial=19, fit=2, refit=[67, 12])
    if mode in ("mix_shift", "mix_hidden"):
        c["shift"] = [11, 13]
    return c


def _meta(c, bank, proof):
    """A slow per-period example, separate from the vectorized receipt builder."""
    n, h = c["n"], c["horizon"]
    m = c["variant"]
    subset = n < N or h < H
    used = dict(bank)
    source = copy.deepcopy(proof)
    if subset:
        used["noise"] = bank["noise"][:n, :h].clone()
        used["drive"] = bank["drive"][:n, :h].clone()
        used["initial"] = bank["initial"][:n].clone()
        source.update(starts=source["starts"][:n], projected=source["projected"][:n],
                      parent_shape=[N, H], subset=[0, n, h], used_hashes=hashes(used),
                      parent_input_id=proof["input_id"])
    sites = bank["sites"].clone()
    if m in ("mix_shift", "mix_hidden"):
        for row in sites:
            for j, step in enumerate([11, 13]):
                row[j] = (int(row[j]) + step) % 64
    drive = torch.stack(used["drive"].unbind(1))
    radius = drive[:, :, :2].norm(dim=-1, keepdim=True)
    rows = []
    for t in range(h):
        if m in ("base", "weaker", "mix_shift"):
            rows.append(drive[t] * {"base": 1., "weaker": .5, "mix_shift": .75}[m])
        else:
            k = {"phase_hold": 0, "amp_hold": t, "phase_slow": t//3, "mix_hidden": t//3}[m]
            a = 0 if m == "amp_hold" else t
            row = radius[a] * (drive[k] / radius[k])
            rows.append(row * .75 if m == "mix_hidden" else row)
    grid, cutoff, factor = {"low": (64, 21, 1), "wide": (128, 42, 1),
                            "fine": (128, 42, 2)}[c["scheme"]]
    re, period, steps, dim, sd = {"turb": (1000., .1, 40, 16, .03),
                                  "jets": (100., .05, 10, 36, .02)}[c["env"]]
    solver = dict(grid=grid, cutoff=cutoff, reynolds=re, period=period, substeps=steps*factor,
                  dt=period/(steps*factor), sensors=dim, noise_std=sd, dtype="complex128")
    box = torch.zeros((8, grid, grid//2+1), dtype=torch.complex128)
    box[:, :22, :22] = bank["jets"][:, :22]
    box[:, -21:, :22] = bank["jets"][:, 22:]
    actual = dict(antenna=torch.view_as_real(box).flatten(1), force=torch.stack(rows),
                  sites=sites, noise=torch.stack(used["noise"].unbind(1)),
                  readout=bank["original_readout"])
    return dict(source=source, solver=solver, fit=tuple(c["refit"]), hashes=hashes(actual),
                weights={"unrelated": "verified separately"}), actual


@pytest.mark.parametrize("env", ["jets", "turb"])
@pytest.mark.parametrize("scheme", ["low", "wide", "fine"])
@pytest.mark.parametrize("mode", MODES)
def test_seven_modes_and_grids(env, scheme, mode):
    c = _job(mode, env, scheme)
    bank, proof = _invented(env)
    meta, actual = _meta(c, bank, proof)
    record = expected(c, bank, proof)
    assert record["configuration"] == ident(c)
    assert verify(c, meta, json.loads(json.dumps(record, allow_nan=False)))
    assert verify(c, json.loads(json.dumps(meta)), record)
    assert record["hashes"] == hashes(actual)
    assert hashes(bank) == {k: proof["inputs"][k] for k in bank}
    assert meta["source"]["parent_input_id"] == proof["input_id"]


@pytest.mark.parametrize(("n", "h"), [(N, H), (N-1, H), (N, H-1), (1, 1)])
def test_complete_parent_and_each_prefix(n, h):
    c = _job("phase_slow", n=n, h=h)
    bank, proof = _invented()
    meta, actual = _meta(c, bank, proof)
    r = expected(c, bank, proof)
    assert verify(c, meta, r)
    full = (n, h) == (N, H)
    assert ("used_hashes" in r["source"]) == (not full)
    assert actual["noise"].shape[:2] == ((H+1 if full else h), n)
    wrong = bank["noise"][:n, :h if full else h+1].transpose(0, 1)
    meta["hashes"]["noise"] = tensor_id(wrong)
    with pytest.raises(ValueError, match=r"hashes\.noise"):
        verify(c, meta, r)


@pytest.mark.parametrize("key", ["force", "sites", "noise", "antenna", "readout"])
def test_changed_actual_despite_intact_parent_and_used_hashes(key):
    c = _job()
    bank, proof = _invented()
    meta, actual = _meta(c, bank, proof)
    r = expected(c, bank, proof)
    if key == "sites":
        actual[key] = bank["sites"]  # forgot both wrapped translations
    else:
        x = actual[key].clone()
        x[len(x)//2, 1] += .01  # interior, leaving first and last rows unchanged
        actual[key] = x
    meta["hashes"] = hashes(actual)
    assert meta["source"] == r["source"]
    with pytest.raises(ValueError, match="hashes[.]" + key):
        verify(c, meta, r)


@pytest.mark.parametrize("field", ["starts", "projected", "inputs", "used_hashes", "subset",
                                   "seed", "parent_input_id", "input_id", "parent_shape"])
def test_source_fields_and_order_cannot_change(field):
    c = _job()
    bank, proof = _invented()
    meta, _ = _meta(c, bank, proof)
    receipt = expected(c, bank, proof)
    value = meta["source"][field]
    if isinstance(value, list):
        value.reverse()
    elif isinstance(value, dict):
        value["noise"] = "a"*64
    else:
        meta["source"][field] = 99
    with pytest.raises(ValueError, match="source[.]" + field):
        verify(c, meta, receipt)


def test_bind_job_fit_clock_keys_and_types():
    c = _job()
    bank, proof = _invented()
    meta, _ = _meta(c, bank, proof)
    r = expected(c, bank, proof)
    with pytest.raises(ValueError, match="configuration"):
        verify(dict(c, initial=20), meta, r)
    with pytest.raises(ValueError, match="fit"):
        verify(c, dict(meta, fit=[12, 67]), r)
    for k, v in meta["solver"].items():
        with pytest.raises(ValueError, match="solver[.]" + k):
            verify(c, dict(meta, solver={**meta["solver"], k: str(v) if k != "dtype" else "complex64"}), r)
    with pytest.raises(ValueError, match="hashes"):
        verify(c, dict(meta, hashes=dict(meta["hashes"], ignored="extra")), r)
    del meta["hashes"]["sites"]
    with pytest.raises(ValueError, match="hashes"):
        verify(c, meta, r)


def test_reject_tampered_parent_even_outside_prefix():
    c = _job()
    bank, proof = _invented()
    bank["noise"][-1, -1, -1] += 1
    with pytest.raises(ValueError, match="inputs.noise"):
        expected(c, bank, proof)
    bank, proof = _invented()
    proof["projected"][-1] = "b"*64
    with pytest.raises(ValueError, match="proof.projected"):
        expected(c, bank, proof)
    bank, proof = _invented()
    proof["inputs"]["forcing"] = "0"*64
    with pytest.raises(ValueError, match="proof.input_id"):
        expected(c, bank, proof)


@pytest.mark.parametrize("patch", [dict(n=5), dict(horizon=0), dict(noise=777),
                                    dict(bank_horizon=10), dict(scheme="typo"),
                                    dict(variant="mix_hiddden"), dict(bank_n=3)])
def test_mismatched_job_or_unknown_variant(patch):
    with pytest.raises(ValueError):
        expected(dict(_job(), **patch), *_invented())
