"""Independent, CPU-only receipt for the seven v10 evaluation interventions.

The supplied parent bank and its sampler proof are the trust boundary. No RNG,
simulator, checkpoint, trajectory or outcome is accessed. The raw field and raw
phase draws are unavailable here, so their digests are *bound* from the proof,
not reconstructed. The caller must authenticate that proof and the precomputed
record, the initial seed assignment and controller weight receipts separately.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

import numpy as np
import torch


_VARIANTS = {"base", "weaker", "phase_hold", "amp_hold", "phase_slow", "mix_shift", "mix_hidden"}
_SHIFTED = {"mix_shift", "mix_hidden"}
_PROOF_KEYS = {"inputs", "input_id", "seed", "starts", "projected"}
_FIELDS = ("source", "fit", "solver", "hashes")


def _require(ok, field):
    if not ok:
        raise ValueError("Invalid evaluation input " + field)


def _json(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _identity(obj):
    return hashlib.sha256(_json(obj).encode()).hexdigest()


def _hash(a):
    # Include dtype and shape, then every element in logical C order.
    if torch.is_tensor(a):
        a = a.detach().numpy()
    buf = np.ascontiguousarray(a)
    digest = hashlib.sha256(str((buf.dtype, buf.shape)).encode())
    digest.update(memoryview(buf).cast("B"))
    return digest.hexdigest()


def _solver(c):
    # Nominal physical clock is shared by all seven interventions.
    _require(c.get("env") in ("jets", "turb"), "env")
    _require(c.get("scheme") in ("low", "wide", "fine"), "scheme")
    jets = c["env"] == "jets"
    period = .05 if jets else .1
    steps = (10 if jets else 40) * (2 if c["scheme"] == "fine" else 1)
    grid = 64 if c["scheme"] == "low" else 128
    return dict(grid=grid, cutoff=(grid-1)//3, reynolds=100. if jets else 1000.,
                period=period, substeps=steps, dt=period/steps, sensors=36 if jets else 16,
                noise_std=.02 if jets else .03, dtype="complex128")


def _parent(c, bank, proof, sensors):
    n, h = c.get("n"), c.get("horizon")
    N, H = c.get("bank_n", n), c.get("bank_horizon", h)
    _require(all(type(x) is int for x in (n, h, N, H)) and 0 < n <= N and 0 < h <= H, "subset")
    if c.get("role") == "confirmation":
        _require((N, H) == (256, 500), "parent_shape")
    spec = {
        "initial": (torch.complex128, (N, 43, 22)),
        "drive": (torch.float64, (N, H, 4)),
        "noise": (torch.float32, (N, H+1, sensors)),
        "sites": (torch.int64, (sensors, 2)),
        "jets": (torch.complex128, (8, 43, 22)),
        "original_readout": (torch.float32, (4096, 8)),
    }
    _require(set(bank) == set(spec), "parent keys")
    _require(set(proof) == _PROOF_KEYS, "proof keys")
    _require(type(proof["seed"]) is int and proof["seed"] == c.get("noise"), "proof.seed")
    ids = proof["inputs"]
    _require(set(ids) == set(spec) | {"raw_initial", "forcing"}, "proof.inputs keys")
    _require(proof["input_id"] == _identity(ids), "proof.input_id")
    for key in ("starts", "projected"):
        _require(isinstance(proof[key], list) and len(proof[key]) == N, "proof." + key)
    for key in (*ids.values(), *proof["starts"]):
        _require(isinstance(key, str) and re.fullmatch("[0-9a-f]{64}", key), "proof digest")
    for key, (dtype, shape) in spec.items():
        a = bank[key]
        _require(torch.is_tensor(a) and a.device.type == "cpu" and a.dtype == dtype
                 and tuple(a.shape) == shape, "parent shape or dtype " + key)
        _require(_hash(a) == ids[key], "proof.inputs." + key)
        _require(np.isfinite(a.detach().numpy()).all(), "nonfinite parent " + key)
    _require(proof["projected"] == [_hash(x) for x in bank["initial"]], "proof.projected")
    # Endpoint grid truncated to integer indices, in row-major order.
    side = math.isqrt(sensors)
    axis = np.arange(side) * 63 // (side-1)
    nominal = np.array([(i, j) for i in axis for j in axis], dtype=np.int64)
    _require(np.array_equal(bank["sites"].numpy(), nominal), "parent sites")
    return n, h, N, H


def _drive(x, variant):
    """Batch-major phase lookup, preserving the float64 operation order for hashing."""
    if variant == "base":
        return x
    if variant in ("weaker", "mix_shift"):
        return x * (.5 if variant == "weaker" else .75)
    # Both quadratures share a radius. Use the first pair for the common
    # normalization, retaining the original phase of each selected source row.
    radii = torch.linalg.vector_norm(x.reshape(*x.shape[:2], 2, 2), dim=-1)
    radius = radii[..., :1]
    _require(bool((radius > 0).all()) and torch.allclose(radius, radii[..., 1:],
             atol=1.e-12, rtol=1.e-12), "drive radii")
    if variant == "amp_hold":
        return (x / radius) * radius[:, :1]
    if variant == "phase_hold":
        return (x[:, :1] / radius[:, :1]) * radius
    # phase_slow and mix_hidden repeat each direction for three periods.
    direction = (x / radius).repeat_interleave(3, dim=1)[:, :x.size(1)]
    shifted = direction * radius
    return shifted * .75 if variant == "mix_hidden" else shifted


def _antenna(jets, grid):
    # Embed signed Fourier row numbers directly. Each coefficient produces an
    # adjacent (real, imaginary) pair. No FFT or GPU arithmetic is required.
    padded = np.zeros((8, grid, grid//2+1), np.complex128)
    k = np.arange(-21, 22)
    padded[:, k % grid, :22] = jets.numpy()[:, k % 43, :]
    return padded.view(np.float64).reshape(8, -1)


def _fit(c):
    if "refit" in c:
        pair = c["refit"]
        _require(isinstance(pair, (list, tuple)) and len(pair) == 2
                 and all(type(i) is int for i in pair), "refit")
        return list(pair)
    block = c.get("fit")
    _require(type(block) is int and 0 <= block < 32, "fit")
    return [511013 + 137*block, 601 + 2*block]


@torch.no_grad()
def expected(c, bank, proof):
    """Return a detached JSON-ready receipt for one job from its untouched CPU parent."""
    solver = _solver(c)
    mode = c.get("variant")
    _require(mode in _VARIANTS, "variant")
    n, h, N, H = _parent(c, bank, proof, solver["sensors"])
    source = json.loads(_json(proof))
    drive = bank["drive"][:n, :h]
    noise = bank["noise"]
    if (n, h) != (N, H):
        # Even an n-only slice drops the extra terminal observation. For the
        # untouched bank the receipt includes H+1 noise rows, not H.
        noise = noise[:n, :h]
        used = dict(bank, initial=bank["initial"][:n], noise=noise, drive=drive)
        source.update(parent_input_id=source["input_id"], parent_shape=[N, H],
                      starts=source["starts"][:n], projected=source["projected"][:n],
                      subset=[0, n, h], used_hashes={k: _hash(a) for k, a in used.items()})
    sites = bank["sites"].numpy()
    if mode in _SHIFTED:
        shift = c.get("shift", [5, 7])
        _require(isinstance(shift, (tuple, list)) and len(shift) == 2
                 and all(type(v) is int for v in shift), "shift")
        if c.get("role") == "confirmation":
            _require(list(shift) == [11, 13], "confirmation shift")
        sites = np.remainder(sites + np.array(shift, dtype=np.int64), 64)
    else:
        _require("shift" not in c, "unexpected shift")
    hashes = dict(force=_hash(_drive(drive, mode).swapaxes(0, 1)), sites=_hash(sites),
                  noise=_hash(noise.swapaxes(0, 1)), antenna=_hash(_antenna(bank["jets"], solver["grid"])),
                  readout=_hash(bank["original_readout"]))
    return dict(configuration=_identity(c), source=source, fit=_fit(c), solver=solver, hashes=hashes)


def _compare(actual, target, path):
    if isinstance(target, dict):
        _require(isinstance(actual, dict) and actual.keys() == target.keys(), path + " keys")
        for k, value in target.items():
            _compare(actual[k], value, path + "." + k)
    elif isinstance(target, list):
        _require(isinstance(actual, (list, tuple)) and len(actual) == len(target), path + " length")
        for i, (value, want) in enumerate(zip(actual, target)):
            _compare(value, want, f"{path}[{i}]")
    else:
        _require(type(actual) is type(target) and actual == target, path)


def verify(c, meta, record):
    """Reject any changed job or input receipt. Ignore statistics and model evidence."""
    _require(set(record) == {"configuration", *_FIELDS}, "record keys")
    _require(record["configuration"] == _identity(c), "configuration")
    for key in _FIELDS:
        _require(key in meta, key)
        _compare(meta[key], record[key], key)
    return True
