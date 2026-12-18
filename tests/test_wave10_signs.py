"""Synthetic observations and file-free recipe checks for the second sign audit."""
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from functools import lru_cache

import numpy as np
import pytest

from pde_wm.wave10 import internal_study, replication
from pde_wm.wave10.public_arrays import pack
from scripts import check_wave10_signs as audit


@lru_cache(maxsize=1)
def matrix():
    jobs = defaultdict(list)
    for phase in replication.PHASES:
        for c in internal_study.recipes(phase):
            jobs[c["env"], c["ds"]].append(c)
    return jobs


def test_public_matrix_without_opening_a_dataset():
    assert internal_study.config_digest() == "ed22b409e1779c1c493f79f7ad6942049be5d23b257ee8863bedf43ef0ef0ad9"
    configs = {c["experiment_id"]: c for block in matrix().values() for c in block}
    assert len(configs) == 3520 and audit.matrix_digest(configs) == audit.CONFIG_SHA256
    assert len(matrix()) == 96
    assert sum(len(audit.endpoints(e)) for e in audit.TASKS) == 53
    for (env, ds), jobs in matrix().items():
        assert len(jobs) == (18 if env == "ks" else 46)
        assert set(audit.endpoints(env)) == set(replication.endpoints(env))
        panels = [c for c in jobs if c["kind"] == "panel"]
        wire = [(c.get("sensors", "default"), "_".join(map(str, a))) for c in panels for a in c["arms"]]
        assert len(wire) == len(set(wire)) and set(wire) == set(audit.arms(env))
        assert {c["seed"] for c in panels} == {42, audit.ASSIGNMENTS[ds]}


def test_all_integer_tails_and_inverted_beta_bounds():
    for w in range(33):
        r = audit.exact(w)
        fair = sum(math.comb(32, j) for j in range(w, 33)) / 2**32
        assert r["exact_p"] == fair
        assert r["bonferroni_p"] == min(1, fair*53)
        assert r["passes"] == int(w >= 26)
        p = r["lower_simultaneous"]
        if w:
            mass = sum(math.comb(32, j)*p**j*(1-p)**(32-j) for j in range(w, 33))
            assert mass == pytest.approx(.05/53, rel=1e-13, abs=0.)
        else:
            assert p == 0.


def example():
    n = 256
    def trace(raw):
        return audit.Trajectory({50: np.full(n, 10.), 500: np.full(n, float(raw))}, np.full(n, 501))
    paths = {name: trace(100) for name in audit.arms("jets").values()}
    paths.update(zero=trace(100), contrast=trace(110), projected=trace(90))
    paths[50], paths[250] = trace(120), trace(130)
    paths[50].cost[50][:] = 8.
    intervals = {cut: np.full(n, 1.) for cut in audit.CUTS}
    return paths, np.ones(n), intervals


def indexed(args):
    rows = audit.batch_events("jets", 511013, *args)
    return {(r["left"], r["right"]): r for r in rows}


def test_direction_ties_denominators_interval_and_random_mean():
    paths, saving, intervals = args = example()
    intervals[50][:] = intervals[500][:] = -999
    intervals[100][:], intervals[200][:], intervals[250][:] = 2., 4., -1.
    saving[:127] = 0.
    paths["random2"].cost[500][:] = 60.
    rows = indexed(args)
    assert rows["projected", "random_mean"]["first"] == pytest.approx(2.)
    assert rows["withdrawal", "middle"]["first"] == pytest.approx(5.)
    assert rows["withdrawal", "middle"]["second"] == pytest.approx(-10.)
    assert rows["withdrawal", "early"]["first"] == pytest.approx(20.)
    assert rows["withdrawal", "early"]["second"] == pytest.approx(-20.)
    assert all(rows[key]["win"] for key in audit.SPECIAL)
    assert rows["reversal", "majority"]["first"] == 129/256
    assert not rows["task_half", "zero"]["win"]
    saving[127] = 0.
    paths[250].cost[500][:] = 120.
    paths[50].cost[50][:] = 10.
    assert all(not indexed(args)[k]["win"] for k in audit.SPECIAL)


def test_mean_of_per_start_gains_and_no_dropped_invalid_paths():
    paths, _, _ = args = example()
    paths["zero"].cost[500][::2] = 1.
    paths["projected"].cost[500][::2] = 1.2
    # Raw mean cost is lower, but the mean of paired percentage gains is negative.
    assert indexed(args)["projected", "zero"]["first"] == pytest.approx(-5.)
    paths["zero"].cost[50][2] = 0.
    assert indexed(args)["withdrawal", "early"]["first"] is None
    paths["zero"].cost[500][0] = np.nan
    assert all(r["failed_starts"] >= 1 and not r["win"] for r in indexed(args).values())


@pytest.mark.parametrize("when,early,middle", [(50, 0, 0), (51, 1, 0), (250, 1, 0), (251, 1, 1)])
def test_active_prefix_and_union_of_alarm_indices(when, early, middle):
    paths, _, _ = args = example()
    paths["contrast"].first_alarm[2] = when
    paths["random2"].first_alarm[3] = paths["random5"].first_alarm[3] = 1
    paths["random3"].cost[500][7] = np.nan
    rows = indexed(args)
    assert not rows["reversal", "majority"]["win"]
    assert rows["withdrawal", "early"]["win"] == early
    assert rows["withdrawal", "middle"]["win"] == middle
    assert rows["projected", "zero"]["win"]
    assert rows["projected", "random_mean"]["failed_starts"] == 2
    assert not rows["projected", "random_mean"]["win"]
    paths["zero"].first_alarm[12] = 500
    assert all(not r["win"] for r in indexed(args).values())


def fake_jobs(env="jets", ds=511013):
    """A small in-memory stand-in for one completed block. No torch or simulator."""
    configs = matrix()[env, ds]
    name, train, val, m, noise, dt, substeps = audit.TASKS[env]
    n, seed = 256, 740000 + ds
    sizes = dict(train_100=train, val_id=val, test_id=n, test_ood=n)
    design = None
    if env != "ks":
        sizes["test_drift"] = n
        points = {k: [[i, j] for i in range(m)]
                  for j, k in enumerate(("random_grid", "state_grid", "task_grid"))}
        cid = audit.digest({k: audit.coordinate_id(v) for k, v in points.items()})
        design = dict(env=env, ds=ds, m=m, noise=noise, points=points, anchor_id="pod",
                      split_id="training", coord_id=cid)
    coords, extras = audit.grid_ids(env, design)
    hashes = dict(initial=f"initial-{ds}", noise="noise", mask="mask", forcing=None if env == "ks" else "fp")
    bank = dict(hashes=hashes, dt=dt, substeps=substeps, period=dt*substeps, n=n, horizon=500,
                eval_seed=seed, zero_id="cpu-zero", input_id=audit.digest(hashes))
    streams = [f"{ds}-{i}" for i in range(8)]
    paired = dict(evaluation_seed=seed, input_id=bank["input_id"], zero_id="gpu-zero")
    common = dict(n=n, horizon=500, offset=0, evaluation_seed=seed, input_id=bank["input_id"],
                  pde_dt=dt, pde_substeps=substeps, period=dt*substeps)
    ones = [1]*n
    costs = {x: [x]*n for x in (0, 80, 90, 100, 110, 120, 130)}
    def trajectory(grid, final, *, monitored=True, zero=False):
        levels = {}
        for h in (20, 50, 100, 200, 500):
            raw = final if h == 500 else (100 if zero else 90)
            # No stored gain is required to compute a sign.
            levels[str(h)] = dict(n=n, raw_cost=costs[raw], zero_cost=costs[100],
                                  state_cost=costs[raw], action_cost=costs[0], physical_failures=0)
        return dict(**common, pair_id=audit.pair_id(bank, "gpu-zero", grid, coords),
                    first_latent=[-1]*n if monitored else None, first_nonfinite=[-1]*n,
                    first_physical=[-1]*n, action_sha256="actions", by_horizon=levels)

    records, fits = [], {}
    for c in configs:
        kind, grid = c["kind"], c.get("sensors", "default")
        if kind == "generate":
            starts = {k: [f"{ds}-{k}-{i}" for i in range(v)] for k, v in sizes.items()}
            data = dict(ds=ds, dataset_env=name, sizes=sizes, starts=starts, checked_development_starts=1,
                        generator=["--seed", str(ds), "--device", "cpu"],
                        protocol=dict(num_sensors=m, noise_std=noise),
                        actual_sha256="dataset", hashes={"train_100": "training"},
                        initial_id={"test_id": hashes["initial"]})
        elif kind == "prepare":
            data = dict(dataset_sha256="dataset", split_id="training", anchor_id="pod")
        elif kind == "bank":
            data = bank
        elif kind == "design":
            data = design
        elif kind == "teach":
            phase, j = c["preregistration"]["phase"], c["shard"]
            if phase in extras:
                data = dict(env=env, ds=ds, shard=j, stream=streams[j], coord_id=extras[phase])
            else:
                data = dict(env=env, ds=ds, n=n, horizon=192, training_seed=5000000+100*ds+j,
                            split="train_100", anchor_id="pod", stream_id=streams[j])
        elif kind in ("observer", "load_filter", "fir"):
            data = dict(c, n=8*n, horizon=192, anchor_id="pod", stream_id=audit.digest(streams),
                        final={"step": 800}, deterministic=kind != "observer", noise_std=noise,
                        sensor_id=coords[grid], state_id=c["experiment_id"], training_labels_id="load")
            fits[grid, c["objective"], c["coverage"]] = data
        elif kind == "panel":
            rows = {"zero": trajectory(grid, 100, monitored=False, zero=True)}
            observers = {}
            for spec in c["arms"]:
                label = "_".join(map(str, spec))
                observers[label] = dict(fits[grid, spec[0], spec[1]])
                final = 100
                if spec[0] == "contrast":
                    final = {"history": 110, "forcing_span": 80}.get(spec[3], 100)
                rows[label] = trajectory(grid, final)
                if final == 110:
                    rows[label]["audit"] = {"saving": ones}
            data = dict(**paired, observer=observers, rows=rows, coordinate_id=coords[grid],
                        geometry={"nulls": list(audit.RANDOM), "random_seed": 960010})
        else:
            assert kind == "switch"
            rows, immediate, prev = {}, {}, 0
            for cut in c["cuts"]:
                final = {0: 100, 50: 120, 250: 130}.get(cut, 110)
                rows[str(cut)] = trajectory("default", final, monitored=False, zero=cut == 0)
                immediate[str(cut)] = [cut-prev]*n
                prev = cut
            data = dict(**paired, rows=rows, immediate=immediate, validated_steps=n*sum(c["cuts"]),
                        source_id=fits["default", "contrast", "extended"]["state_id"], source_actions="actions")
        records.append(dict(configuration=c, experiment_id=c["experiment_id"], metrics=data,
                            environment=env, dataset_seed=ds, training_seed=c.get("seed"),
                            device=c.get("device", "cpu"), status="complete", exit_code=0,
                            evaluation_seed=data.get("evaluation_seed", data.get("eval_seed")),
                            git_commit="fake", source_sha256="fake"))
    return records


def test_fixed_coordinate_hashes_match_synthetic_int64_tensors():
    # Captured from the fixed CPU coordinate constructors, without any trajectories.
    assert audit.grid_ids("ks", None)[0]["default"] == (
        "0cb24ee3304467d50aa7086f452354f124dea02434e313615b9e9b85d4c0bcef")
    for env, expected in {
        "jets": ("1d117b8e6d243680964733eb3da5a6891133722e5863d64f775503e86fbd9a96",
                 "053b0c0985310984b97d22d647867c3a9b98834c41ad38439a265113d25502f9",
                 "a16795bce82c7b22a08674ef7bdbdc53cdd723b829ae296a3d7e971cb59ba0e8"),
        "turb": ("b6c989ba64e98ed1504811d17e7fe49acf8e5cdfa3d79f6d86ce35d65106f7d2",
                 "6e44d5ef2a17080235d7995cc16c97177fff703128bfe2b261c75e94f393e3a0",
                 "8de6ed3e8b32be12bbf850d644e63e4b4475372f535de7950b49e2e2badc27f7"),
    }.items():
        design = next(r["metrics"] for r in fake_jobs(env) if r["configuration"]["kind"] == "design")
        coords, _ = audit.grid_ids(env, design)
        assert tuple(coords[k] for k in ("default", "cosine_grid", "sine_grid")) == expected


@pytest.mark.parametrize("damage,match", [
    ("pair", "pairing"), ("coordinate", "coordinates"), ("alarm", "first_nonfinite"),
    ("fit", "swapped fit"), ("seed", "training assignment"), ("input", "shared input"),
    ("denominator", "denominator at H50"), ("prefix", "prefix"), ("source", "withdrawal source"),
    ("position", "load-filter positions"), ("missing", "panel arm"), ("repeated", "Repeated"),
    ("delta", "Immediate savings"), ("slice", "trajectory slice"), ("latent", "latent monitor"),
    ("physical", "first_physical"), ("numerical", "first_nonfinite"), ("labels", "load training labels"),
    ("generator", "generator or split"),
])
def test_reject_misaligned_evidence(damage, match):
    records = fake_jobs()
    main = next(r["metrics"] for r in records if r["configuration"].get("work_audit"))
    source = main["rows"]["contrast_extended_0.25_history"]
    replay = next(r["metrics"] for r in records if r["configuration"]["kind"] == "switch")
    early = replay["rows"]["50"]["by_horizon"]["50"]
    fit = next(r["metrics"] for r in records if r["configuration"]["kind"] == "load_filter")
    seen = set()
    if damage == "pair":
        source["pair_id"] = "swapped"
    elif damage == "coordinate":
        main["coordinate_id"] = "shifted"
    elif damage == "alarm":
        source["first_nonfinite"].pop()
    elif damage == "fit":
        main["observer"]["contrast_extended_0.25_history"]["state_id"] = "swapped"
    elif damage == "seed":
        fit["seed"] = 601
    elif damage == "input":
        main["input_id"] = "other"
    elif damage == "denominator":
        early["zero_cost"] = [1.]*256
    elif damage == "prefix":
        early["raw_cost"] = [3.]*256
    elif damage == "source":
        replay["source_actions"] = "other"
    elif damage == "position":
        fit["sensor_id"] = "shifted"
    elif damage == "missing":
        del main["rows"]["state_extended_0.25_history"]
    elif damage == "repeated":
        seen.add("511013-test_id-4")
    elif damage == "delta":
        replay["immediate"]["100"][1] += 1.
    elif damage == "slice":
        source["offset"] = 1
    elif damage == "latent":
        source["first_latent"] = None
    elif damage == "physical":
        source["first_physical"] = None
    elif damage == "numerical":
        source["first_nonfinite"] = None
    elif damage == "labels":
        fit["training_labels_id"] = "other"
    elif damage == "generator":
        next(r for r in records if r["configuration"]["kind"] == "generate")["metrics"]["generator"][1] = "42"
    with pytest.raises(ValueError, match=match):
        audit.check_batch("jets", 511013, records, seen)


def fake_tables():
    """Closed-form expected events for fake_jobs, independently of the audit logic."""
    events, signs = [], []
    for env in ("ks", "turb", "jets"):
        for a, b in replication.endpoints(env):
            first, second = 0., None
            if a == "contrast":
                first = -10.
            if a == "projected":
                first = 30. if b == "contrast" else 20.
            if a == "reversal":
                first = 1.
            if a == "withdrawal":
                first, second = (10., -20.) if b == "early" else (200., -10.)
            win = int(first > 0)
            for ds, t in replication.BLOCKS:
                events.append(dict(dataset=ds, training_label=t, environment=env, left=a, right=b,
                                   first=first, second=second, failed_starts=0, win=win))
            signs.append(dict(environment=env, left=a, right=b, n=32, wins=32*win, win_rate=float(win),
                              with_failed_starts=0, exact_p=2.**-32 if win else 1.,
                              bonferroni_p=53*2.**-32 if win else 1.,
                              lower_simultaneous=(.05/53)**(1/32) if win else 0., passes=win))
    return events, signs


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(reversed(rows))


def test_full_cli_temporary_synthetic_shards(tmp_path):
    archive = tmp_path/"wave10_archive"
    destination = archive/"replication"
    destination.mkdir(parents=True)
    events, signs = fake_tables()
    write_table(destination/"batch_events.csv", events)
    write_table(destination/"sign_tests.csv", signs)
    # Deliberately point unrelated stems at nonexistent files.
    files = {"confirm_ks_310017_inputs.jsonl.gz": {}, "protocols.jsonl.gz": {}}
    for env in ("jets", "ks", "turb"):
        for i in range(8):
            name = f"replica_{env}_{i}.jsonl.gz"
            h, count = hashlib.sha256(), 0
            with gzip.open(tmp_path/name, "wb", compresslevel=1) as out:
                for ds, _ in replication.BLOCKS[4*i:4*i+4]:
                    for row in reversed(fake_jobs(env, ds)):
                        if ds == 511013 and row["configuration"]["kind"] == "panel":
                            # Exercise the storage codec on every panel in the first block.
                            for arm in row["metrics"]["rows"].values():
                                for checkpoint in arm["by_horizon"].values():
                                    checkpoint["gain"] = [100-v for v in checkpoint["raw_cost"]]
                            row = pack(row)
                        raw = json.dumps(row, separators=(",", ":")).encode()+b"\n"
                        h.update(raw)
                        out.write(raw)
                        count += 1
            files[name] = dict(records=count, uncompressed_sha256=h.hexdigest())
    (tmp_path/"wave10_manifest.json").write_text(json.dumps({"files": files}), encoding="utf-8")
    audit.main(["--results", str(tmp_path)])
    report = json.loads((destination/"independent_checks.json").read_text(encoding="utf-8"))
    assert report["status"] == "verified"
    assert report["batch_events"]["rows"] == 1696
    assert report["sign_tests"]["rows"] == len(report["tests"]) == 53
    assert sum(r["passes"] for r in report["tests"]) == 21


def test_csv_rejects_duplicate_omitted_and_changed_values(tmp_path):
    rows, signs = fake_tables()
    path = tmp_path/"events.csv"
    keys = ("environment", "left", "right", "dataset", "training_label")
    for bad in (rows[:-1], rows + rows[:1], [dict(rows[0], training_label=42), *rows[1:]],
                [dict(rows[0], first="nan"), *rows[1:]], [dict(rows[0], second=0.), *rows[1:]]):
        write_table(path, bad)
        with pytest.raises(ValueError):
            audit.compare(path, rows, keys)
    for name in ("wins", "exact_p", "bonferroni_p", "lower_simultaneous", "passes"):
        write_table(path, [{**signs[0], name: 123}, *signs[1:]])
        with pytest.raises(ValueError, match=name):
            audit.compare(path, signs, keys[:3])
    with pytest.raises(ValueError, match="Incomplete"):
        audit.sign_tests(rows[:-1])
    with pytest.raises(ValueError, match="mismatched"):
        audit.sign_tests([dict(rows[0], training_label=42), *rows[1:]])
