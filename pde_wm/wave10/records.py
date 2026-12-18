"""Checked readers for sharded Wave 10 outcomes. No PyTorch runtime is needed."""
from __future__ import annotations

import gzip
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .statistics import group_summary, paired_summary


def read_records(results, stems=None):
    root = Path(results)
    manifest = json.loads((root/"wave10_manifest.json").read_text(encoding="utf-8"))
    seen = set()
    for name, info in manifest["files"].items():
        key = Path(name).name.split(".")[0]
        if key == "protocols" or stems is not None and key not in stems:
            continue
        h = hashlib.sha256()
        count = 0
        with gzip.open(root/name, "rb") as f:
            for line in f:
                h.update(line)
                row = json.loads(line)
                if "trajectory_storage" in row:
                    from .public_arrays import unpack
                    unpack(row)
                if row["experiment_id"] in seen:
                    raise ValueError("Duplicate experiment ID")
                seen.add(row["experiment_id"])
                count += 1
                yield row
        if count != info["records"] or h.hexdigest() != info["uncompressed_sha256"]:
            raise ValueError(f"Corrupted shard {name}")
    if stems is None and len(seen) != manifest["jobs"]:
        raise ValueError("Manifest count differs")


def timed_flag(v, h):
    x = np.asarray(v, dtype=int)
    return (x > 0) & (x <= h)


def cost(x):
    return np.asarray(x, dtype=np.float64)


def same(x, y):
    return np.array_equal(x, y, equal_nan=True)


def finite(x):
    return float(x) if np.isfinite(x) else None


def rate_ci_power(x, target_d=3, target_s=5, target_n=256):
    """Method-of-moments variance projection for a crossed, balanced effect.

    Projection treats training, dataset and nested trajectory random effects as
    additive with dataset x train and train x within-dataset interactions.
    Negative components are conservatively floored at zero. This is a planning
    approximation from development, not a guarantee of 80% power.
    """
    d, s, n = x.shape
    if not np.isfinite(x).all() or min(d, s, n) < 2:
        return None
    mean = x.mean()
    dm = x.mean((1,2), keepdims=True)
    sm = x.mean((0,2), keepdims=True)
    dsm = x.mean(2, keepdims=True)
    dnm = x.mean(1, keepdims=True)
    resid = x - dsm - dnm + dm
    ms_e = np.square(resid).sum() / (d*(n-1)*(s-1))
    ms_ds = n*np.square(dsm - dm - sm + mean).sum()/((d-1)*(s-1))
    ms_dn = s*np.square(dnm - dm).sum()/(d*(n-1))
    ms_d = n*s*np.square(dm - mean).sum()/(d-1)
    ms_s = d*n*np.square(sm - mean).sum()/(s-1)
    v = dict(dataset=max(0., (ms_d-ms_ds-ms_dn+ms_e)/(s*n)),
             train=max(0., (ms_s-ms_ds)/(d*n)), trajectory=max(0., (ms_dn-ms_e)/s),
             interaction=max(0., (ms_ds-ms_e)/n), residual=ms_e)
    def sig(d0,s0,n0):
        return float(np.sqrt(v["dataset"]/d0 + v["train"]/s0 + v["trajectory"]/(d0*n0)
                             + v["interaction"]/(d0*s0) + v["residual"]/(d0*s0*n0)))
    return dict(variance=v, estimate=float(mean), development_se=sig(d,s,n),
                targets=[dict(datasets=dd, seeds=ss, trajectories=nn, normal_se=sig(dd,ss,nn),
                              mde_80_pct=2.801585218*sig(dd,ss,nn))
                         for dd,ss,nn in ((target_d,target_s,target_n), (target_d,target_s,2*target_n),
                                          (2*target_d,target_s,target_n), (target_d,2*target_s,target_n))])


@dataclass
class Panel:
    ids: tuple
    seeds: tuple
    pairs: tuple
    J: np.ndarray
    J0: np.ndarray
    physical: np.ndarray
    latent: np.ndarray | None
    numerical: np.ndarray
    action: np.ndarray
    field: np.ndarray

    @property
    def gain(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.isfinite(self.J0) & (self.J0>0), (self.J0-self.J)/self.J0*100., np.nan)

    def summarize(self, B=20000):
        info = group_summary(self.J,self.J0,physical_failure=self.physical,latent_failure=self.latent,
                             numerical_failure=self.numerical,B=B)
        info.update(dataset_seeds=self.ids, training_labels=self.seeds,
                    nonfinite_control_cost=int((~np.isfinite(self.J)).sum()),
                    invalid_zero_denominators=int(((~np.isfinite(self.J0)) | (self.J0 <= 0)).sum()),
                    first_numerical_events=int(self.numerical.sum()),
                    mean_field_cost=finite(self.field.mean()), mean_effort=finite(self.action.mean()))
        return info

    def compare(self, reference, B=20000):
        if self.ids != reference.ids or self.pairs != reference.pairs or not same(self.J0, reference.J0):
            raise ValueError("Incompatible scenario, measurement draws or denominator")
        if min(len(self.seeds), len(reference.seeds)) > 1 and self.seeds != reference.seeds:
            raise ValueError("Two learned methods must have identical training labels")
        return paired_summary(self.J, reference.J, self.J0, physical_failure=self.physical,
                              latent_failure=self.latent, reference_physical_failure=reference.physical,
                              reference_latent_failure=reference.latent, B=B)


class Group:
    def __init__(self):
        self.rows = defaultdict(lambda: defaultdict(dict))

    def add(self, ds, seed, m, eid, allow_repeat=False):
        offset = m.get("offset", 0)
        old = self.rows[ds][seed].get(offset)
        if old is not None:
            if (not allow_repeat or old[0]["pair_id"] != m["pair_id"]
                    or old[0]["by_horizon"] != m["by_horizon"]):
                raise ValueError(f"Duplicate/changed measurement {eid}")
            return
        self.rows[ds][seed][offset] = (m,eid)

    def horizon(self, h, expected_n=None):
        ids = tuple(sorted(self.rows))
        seeds = tuple(sorted(self.rows[ids[0]]))
        if not all(tuple(sorted(self.rows[i])) == seeds for i in ids):
            raise ValueError("Incomplete dataset x training panel")
        data = defaultdict(list)
        pairs = []
        null_latent = 0
        n = None
        for i in ids:
            ref_pair = None
            for s in seeds:
                values = defaultdict(list)
                pair = []
                expected = 0
                for offset, (m,eid) in sorted(self.rows[i][s].items()):
                    if offset != expected:
                        raise ValueError("Gaps or overlaps in evaluation slices")
                    expected += m["n"]
                    a = m["by_horizon"][str(h)]
                    for field in ("raw_cost", "zero_cost", "gain", "action_cost", "state_cost"):
                        values[field].extend(a[field])
                        if len(a[field]) != m["n"]:
                            raise ValueError(f"{eid} has inconsistent counts for {field}")
                    for field in ("first_physical", "first_nonfinite", "first_latent"):
                        if m.get(field) is None:
                            if field != "first_latent":
                                raise ValueError(f"Missing {field} in {eid}")
                            null_latent += m["n"]
                            values[field].extend([-1]*m["n"])
                        else:
                            values[field].extend(m[field])
                    pair.append((offset, m["n"], m["pair_id"]))
                if ref_pair is None:
                    ref_pair = tuple(pair)
                elif tuple(pair) != ref_pair:
                    raise ValueError("Sensor, forcing or zero hashes differ across trained controllers")
                if n is None:
                    n = expected
                if expected != n or expected_n is not None and n != expected_n:
                    raise ValueError("Observation counts differ from planned size")
                for key, v in values.items():
                    data[key].append(v)
            pairs.append(ref_pair)
        if null_latent not in (0, len(ids)*len(seeds)*n):
            raise ValueError("Mixed latent flag definitions")
        arrays = {k: cost(v).reshape(len(ids),len(seeds),n) for k,v in data.items()}
        z = arrays["zero_cost"]
        if not same(z, np.broadcast_to(z[:,:1],z.shape)):
            raise ValueError("Zero reference not shared across training labels")
        result = Panel(ids, seeds, tuple(pairs), arrays["raw_cost"], z[:, :1],
                       timed_flag(arrays["first_physical"], h),
                       None if null_latent else timed_flag(arrays["first_latent"], h),
                       timed_flag(arrays["first_nonfinite"], h), arrays["action_cost"], arrays["state_cost"])
        if not np.allclose(result.gain, arrays["gain"], rtol=1.e-5, atol=1.e-5, equal_nan=True):
            raise ValueError("Reported gain does not match raw and zero costs")
        return result
