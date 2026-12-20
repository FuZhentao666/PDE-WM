"""Input-only overlap audit for Wave-10 Turb/Jets development and new assignments.

The historical allowlist is fixed here. No outputs search, panel decoding, model
loading, or policy scoring. The optional CPU replay retains regenerated fields
only after comparing their parent digests with historical input receipts.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/wave10_archive"
PACKET = ROOT / "output/review/inputs.zip"
ENVS = ("turb", "jets")
SPLITS = ("train_100", "val_id", "test_id", "test_ood", "test_drift")
PREFLIGHT = ("phase", "return", "signed_replay", "persistence", "veto", "charge")
HEX = re.compile("[0-9a-f]{64}")
SCHEMA = "wave10-input-overlap-v1"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(x):
    return sha256(json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _parts(row, key, hashes, n=None):
    values = [hashes] if isinstance(hashes, str) else list(hashes)
    need(values and all(isinstance(v, str) and HEX.fullmatch(v) for v in values),
         f"Invalid SHA256 list {row['id']} {key}")
    need(n is None or len(values) == n, f"Wrong count {row['id']} {key}")
    need(key not in row["parts"], f"Duplicate field {key}")
    row["parts"][key] = values


def _seed(row, label, start, count=1):
    need(type(start) is int and type(count) is int and count > 0 and 0 <= start <= 2**64-count,
         f"Invalid seed range {label}")
    row["seeds"].append([label, start, start+count-1])


def _fit(row, seed, steps=800):
    _seed(row, "initialization", seed)
    _seed(row, "observer_updates", 8_000_000 + seed*10000, steps)


def _teachers(row, ds, teaching):
    need(len(teaching) == 8, f"Need all eight teacher shards in {row['id']}")
    for j, entry in enumerate(teaching):
        seed = 5_000_000 + 100*ds + j
        need(entry["training_seed"] == seed and entry.get("ds", ds) == ds
             and entry.get("env", row["env"]) == row["env"] and entry.get("split", "train_100") == "train_100",
             f"Wrong teacher assignment {row['id']} shard {j}")
    _seed(row, "teacher_sampling", teaching[0]["training_seed"], 8)
    _seed(row, "teacher_forcing", teaching[0]["training_seed"]+17, 8)
    _parts(row, "teacher_input", [a["input_id"] for a in teaching], 8)
    streams = [a["stream_id"] for a in teaching]
    _parts(row, "teacher_stream", streams, 8)
    _parts(row, "teacher_stack", digest(streams))


def _noise(row, seed):
    _seed(row, "sensor_noise", seed)
    _seed(row, "forcing", seed+17)


def _row(name, env, role):
    need(isinstance(name, str) and name and env in ENVS and isinstance(role, str) and role,
         "Each assignment needs id, env and role")
    return dict(id=name, env=env, role=role, parts={}, seeds=[], gaps=[])


def _proof(row, initial, noise, proof):
    starts = proof["starts"]
    n, inputs = len(starts), proof["inputs"]
    need(proof["seed"] == noise and proof["input_id"] == digest(inputs),
         f"Changed input identity or noise assignment {row['id']}")
    _seed(row, "initial", initial)
    _noise(row, noise)
    _parts(row, "raw", starts)
    _parts(row, "input_id", proof["input_id"])
    compact = "raw_initial" in inputs
    _parts(row, "raw_bank", inputs["raw_initial" if compact else "initial"])
    if compact:
        _parts(row, "projected", proof["projected"], n)
        _parts(row, "projected_bank", inputs["initial"])
        _parts(row, "drive_bank", inputs["drive"])
    _parts(row, "noise_bank", inputs["noise"])
    _parts(row, "forcing_bank", inputs["forcing"])
    row["replay"] = dict(initial=initial, noise=noise, n=n, horizon=500)


def _split(row, fp):
    env = row["env"]
    need(fp.get("dataset_env", f"ns2d_{env}_switch") == f"ns2d_{env}_switch", "Wrong fingerprint task")
    for name in ("starts", "sizes", "hashes"):
        need(set(fp[name]) == set(SPLITS), f"Incomplete {name} in {row['id']}")
    for k in SPLITS:
        _parts(row, "raw:"+k, fp["starts"][k], fp["sizes"][k])
        _parts(row, "split:"+k, fp["hashes"][k])
        if "initial_id" in fp:
            _parts(row, "raw_bank:"+k, fp["initial_id"][k])
    need(fp.get("n_distinct", sum(fp["sizes"].values())) == sum(fp["sizes"].values()),
         "Wrong declared start count")


def _assignment(c):
    row = _row(c["id"], c["env"], c["role"])
    need("proof" in c or "fingerprint" in c, "Missing assignment evidence")
    if "proof" in c:
        proof = c["proof"]
        need("raw_initial" in proof["inputs"] and "projected" in proof, "Expected wave10_veto.inputs proof")
        _proof(row, c["initial"], c["noise"], proof)
        for name in ("noise_rows", "drive_rows"):
            if name in c:
                _parts(row, name, c[name], len(proof["starts"]))
            else:
                row["gaps"].append(name)
        if "random" in c:
            _seed(row, "random_gate", c["random"])
    if "fingerprint" in c:
        ds = c["ds"]
        _seed(row, "dataset", ds)
        _fit(row, c["seed"], c.get("updates", 800))
        fp = c["fingerprint"]
        need(fp.get("ds", ds) == ds, "Wrong training dataset")
        _split(row, fp)
        if "projected_splits" in c:
            for k in SPLITS:
                _parts(row, "projected:"+k, c["projected_splits"][k], fp["sizes"][k])
        else:
            row["gaps"].append("training_projected")
        if "teaching" in c:
            _teachers(row, ds, c["teaching"])
        else:
            row["gaps"].append("teaching")
            _seed(row, "teacher_sampling", 5_000_000+100*ds, 8)
            _seed(row, "teacher_forcing", 5_000_017+100*ds, 8)
    return row


def _read_json(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rb") as f:
        return json.load(f)


def _references(archive, packet):
    """Input-only review member, cross-checked against the archive's individual digests."""
    with (archive/"evidence/input_digests.csv").open(encoding="utf8", newline="") as f:
        regular = {(r["env"], int(r["dataset"])): r["reference"] for r in csv.DictReader(f) if r["env"] in ENVS}
    precision = _read_json(archive/"evidence/refit_inputs.json")["receipts"]
    expected = {**regular, **{("jets", int(k)): v for k, v in precision.items()}}
    need(len(regular) == 74 and len(expected) == 394, "Incomplete archived dataset receipts")
    refs = {}
    if packet and packet.is_file():
        with zipfile.ZipFile(packet) as z:
            for member in ("inputs.json", "refits.json"):
                if member not in z.namelist():
                    continue
                for row in json.loads(z.read(member)):
                    if row["env"] in ENVS:
                        key = (row["env"], row["dataset"])
                        need(key not in refs and digest(row) == expected[key], "Review input digest mismatch")
                        refs[key] = row
    return expected, refs


def _value(line, key):
    """Only parse an explicitly requested input field, never a whole archived job."""
    pos = line.find(b'"'+key.encode()+b'"')
    need(pos >= 0, f"Missing archived field {key}")
    tail = line[line.index(b":", pos)+1:].lstrip()
    return json.JSONDecoder().raw_decode(tail.decode("utf-8"))[0]


def _archives(archive):
    # These fixed legacy files mix metadata and other records. Filter on the
    # registration prefix before decoding even a single input field.
    yield archive/"records/procedures.jsonl.gz"
    for env in ENVS:
        for d in (310017, 310019, 310031, 310043, 310049):
            yield archive/f"records/confirm_{env}_{d}_inputs.jsonl.gz"
        for k in range(8):
            yield archive/f"records/replica_{env}_{k}.jsonl.gz"
    for k in range(0, 320, 32):
        yield archive/f"jets_precision/blocks_{k:03d}.jsonl.gz"


def _receipts(archive):
    starts, teachers, banks = {}, defaultdict(dict), {}
    dev_seeds = set()
    kinds = re.compile(rb'"kind"\s*:\s*"(generate|precision_prepare|precision_evaluate|teach|bank|observer)"')
    for path in _archives(archive):
        with gzip.open(path, "rb") as f:
            for line in f:
                tag = kinds.search(line[:1150])
                if not tag:
                    continue
                kind = tag[1].decode()
                if kind == "observer" and path.name != "procedures.jsonl.gz":
                    continue
                c = _value(line, "configuration")
                env, ds = c.get("env"), c.get("ds")
                if env not in ENVS:
                    continue
                need(c["kind"] == kind, "Mismatched input record")
                key = env, ds
                if kind == "observer":
                    dev_seeds.add((env, ds, c["seed"]))
                    continue
                raw = line[line.index(b'"metrics"'):]
                if kind in ("generate", "precision_prepare"):
                    need(key not in starts, "Duplicate generation receipt")
                    starts[key] = dict(starts=_value(raw, "starts"), initial_id=_value(raw, "initial_id"),
                                       hashes=_value(raw, "hashes" if kind == "generate" else "split_hashes"))
                    if kind == "precision_prepare":
                        raw = raw[raw.index(b'"bank"'):]
                if kind in ("precision_prepare", "bank"):
                    if kind == "bank" and (c.get("cohort") not in ("confirm", "dev")
                                          or c["schedule"] != "multi_jump" or c["refine"] != 1):
                        continue
                    need(key not in banks, "Duplicate main input receipt")
                    banks[key] = dict(inputs=_value(raw, "hashes"), noise=_value(raw, "eval_seed"),
                                      input_id=_value(raw, "input_id"))
                if kind == "teach" and b'"stream_id"' in raw:
                    j = c["shard"]
                    need(j not in teachers[key], "Duplicate teacher shard")
                    teachers[key][j] = {k: _value(raw, k) for k in ("training_seed", "input_id", "stream_id")}
                if kind == "precision_evaluate":
                    # Restrict the slice to teacher metadata. The other evaluation fields are ignored.
                    chunk = raw[raw.index(b'"continuations"'):].split(b"]", 1)[0]
                    for j, item in enumerate(chunk.split(b"{")[1:]):
                        teachers[key][j] = {k: _value(item, k) for k in ("training_seed", "input_id", "stream_id")}
    return starts, teachers, banks, dev_seeds


def _historical(archive, packet):
    expected, refs = _references(archive, packet)
    starts, teachers, banks, dev_seeds = _receipts(archive)
    development = {(e, ds) for e in ENVS for ds in (42, 202709)}
    need(set(starts) == set(expected) and set(banks) == set(teachers) == set(starts) | development,
         "Missing or extra historical input assignments")
    rows = []
    for key, bank in sorted(banks.items()):
        env, ds = key
        precision = ds >= 17150033
        role = "development" if key in development else "precision" if precision else "primary"
        row = _row(f"{role}/{env}/{ds}", env, role)
        _seed(row, "dataset", ds)
        _noise(row, bank["noise"])
        if precision:
            j, remainder = divmod(ds-17150033, 1103)
            need(0 <= j < 320 and not remainder, "Unexpected precision assignment")
            _fit(row, 130019+37*j)
        elif role == "development":
            for task, old, label in sorted(dev_seeds):
                if (task, old) == key:
                    _fit(row, label)
        entries = [teachers[key][j] for j in range(8)]
        _teachers(row, ds, entries)
        inp = bank["inputs"]
        need(bank["input_id"] == digest(inp) and bank["noise"] == 740000+ds, "Bad main bank")
        _parts(row, "input_id", bank["input_id"])
        _parts(row, "noise_bank", inp["noise"])
        _parts(row, "forcing_bank", inp["forcing"])
        if key in starts:
            fp = starts[key]
            fp["sizes"] = {k: len(seq) for k, seq in fp["starts"].items()}
            brief = dict(env=env, dataset=ds, sizes=fp["sizes"], fields=fp["hashes"],
                         starts={k: dict(tensor=fp["initial_id"][k], ordered=digest(v))
                                 for k, v in fp["starts"].items()},
                         bank=inp, input_id=bank["input_id"], teachers=row["parts"]["teacher_input"])
            need(digest(brief) == expected[key] and inp["initial"] == fp["initial_id"]["test_id"],
                 f"Historical input fingerprint changed {key}")
            _split(row, fp)
        else:
            # The phase preflight supplies the pooled early development starts.
            _parts(row, "raw_bank:test_id", inp["initial"])
        row["replay"] = dict(ds=ds, n=64 if role == "development" else 256, noise=bank["noise"], horizon=500)
        rows.append(row)

    seen = {e: set() for e in ENVS}
    for row in rows:
        if row["role"] == "primary":
            for k in SPLITS:
                seen[row["env"]].update(row["parts"]["raw:"+k])
    for name in PREFLIGHT:
        doc = _read_json(archive/name/"preflight.json.gz")
        receipt = doc.pop("sha256")
        need(digest(doc) == receipt, f"Invalid {name} preflight identity")
        if name == "phase":
            for env in ENVS:
                ds = doc["development"][env]
                _parts(row := _row("early/"+env, env, "early"), "raw", ds)
                rows.append(row)
                seen[env].update(ds)
                prior = doc["earlier"][env]
                need(set(prior["starts"]) == seen[env] and len(seen[env]) == prior["count"]
                     and digest(prior["starts"]) == prior["ident"], "Inconsistent primary or early inputs")
        elif name == "persistence":
            earlier = set(doc["earlier"])
            need(seen["jets"] <= earlier, "Incomplete persistence reference")
            _parts(row := _row("legacy/jets", "jets", "legacy"), "raw", sorted(earlier-seen["jets"]))
            rows.append(row)
            seen["jets"] = earlier
        elif "earlier" in doc:
            for env in ENVS:
                need(set(doc["earlier"][env]) == seen[env], f"Changed earlier roster {name}")
        need(len(doc["banks"]) == (32 if name == "persistence" else 64), "Wrong historical bank count")
        for key, proof in sorted(doc["banks"].items()):
            env, initial = ("jets", key) if name == "persistence" else key.split("_")
            row = _row(f"{name}/{env}/{initial}", env, name)
            _proof(row, int(initial), proof["seed"], proof)
            rows.append(row)
            seen[env].update(proof["starts"])

    # Keep the original and repaired Torch ranges. NumPy reset labels belong to
    # a different generator and are not used for a Torch seed match.
    ranges = set()
    for file in ("generator_ranges.csv", "generator_repaired.csv"):
        with (archive/"streams"/file).open(encoding="utf8", newline="") as f:
            for item in csv.DictReader(f):
                if item["engine"] != "torch":
                    continue
                start, last, step, count = (int(item[k]) for k in ("first", "last", "step", "count"))
                need(step > 0 and count > 0 and start+step*(count-1) == last, "Broken historical stream range")
                title = "/".join(item[k] for k in ("study", "group", "role"))
                if step == 1:
                    ranges.add((title, start, last))
                else:
                    ranges.update((title, s, s) for s in range(start, last+1, step))
    return dict(schema=SCHEMA, rows=rows, ranges=sorted(ranges), review_matches=len(refs),
                input_assignments=len(expected), gaps=[], replay_failures=[])


def _coverage(history):
    by_task = {}
    for env in ENVS:
        rows = [r for r in history["rows"] if r["env"] == env]
        counts = Counter()
        distinct = defaultdict(set)
        for row in rows:
            for label, values in row["parts"].items():
                field = label.split(":")[0]
                counts[field] += len(values)
                distinct[field].update(values)
        by_task[env] = dict(rows=len(rows), occurrences=dict(counts),
                            distinct={k: len(v) for k, v in distinct.items()},
                            sources=dict(Counter(r["role"] for r in rows)))
    return by_task


def build_history(archive=ARCHIVE, packet=PACKET, *, replay=False, bank_roots=(), risk_dev=False, progress=False):
    """Build from the named archive. Optional worker replay reads only input tensors."""
    out = _historical(Path(archive), Path(packet) if packet else None)
    return enrich_history(out, replay=replay, bank_roots=bank_roots, risk_dev=risk_dev, progress=progress)


def enrich_history(out, *, replay=False, bank_roots=(), risk_dev=False, progress=False):
    """Add a worker-side replay in place to a compact, archived-only index."""
    need(out.get("schema") == SCHEMA and "replay_runtime" not in out
         and all(row["role"] != "risk_recipe" for row in out["rows"]), "Supply the unaugmented index")
    out["gaps"] = []
    if out["review_matches"] != out["input_assignments"]:
        out["gaps"].append("review_packet_partial_or_unavailable")
    if replay or bank_roots:
        _supplement(out, bank_roots, replay, progress=progress)
    if risk_dev:
        _risk_dev(out)
    else:
        out["gaps"].append("risk_development_not_replayed")
    out["coverage"] = _coverage(out)
    for env, cov in out["coverage"].items():
        count = cov["occurrences"]
        if count["projected"] < count["raw"]:
            out["gaps"].append(f"{env}:projected_partial")
        for key in ("noise_rows", "drive_rows"):
            if any(key not in r["parts"] for r in out["rows"] if r["env"] == env and "replay" in r):
                out["gaps"].append(f"{env}:{key}_partial")
    out["gaps"].extend(["no_claim_beyond_named_wave10_assignments", "no_prefix_or_near_duplicate_test"])
    return out


def _fields(row):
    for label, hashes in row["parts"].items():
        key = label.split(":")[0]
        for index, value in enumerate(hashes):
            yield key, value, label, index


def _seed_hits(new, history):
    """Report intersections as intervals, including conservative 32-bit aliases."""
    def ranges(rows):
        for row in rows:
            for role, lo, hi in row["seeds"]:
                yield f"{row['id']}/{role}", lo, hi

    size = 2**32

    def fragments(name, lo, hi):
        need(0 <= lo <= hi and hi-lo < size, f"Bad seed interval {name}")
        while lo <= hi:
            shift = lo//size*size
            end = min(hi, shift+size-1)
            yield lo-shift, end-shift, shift, name
            lo = end+1

    prior = [*history["ranges"], *ranges(history["rows"])]
    current = sorted(chunk for entry in ranges(new) for chunk in fragments(*entry))
    begins = [item[0] for item in current]
    span = max((b-a for a, b, _, _ in current), default=0)
    out = []

    def search(old, scope, cutoff):
        a, b, ofs, owner = old
        for i in range(bisect_left(begins, a-span), bisect_right(begins, b, hi=cutoff)):
            x, y, base, name = current[i]
            lo, hi = max(a, x), min(b, y)
            if lo <= hi:
                out.append(dict(scope=scope, match="exact" if ofs == base else "low32",
                                new=name, other=owner, first=base+lo, other_first=ofs+lo, count=hi-lo+1))
    for entry in prior:
        for item in fragments(*entry):
            search(item, "history", len(current))
    for i, item in enumerate(current):
        search(item, "new", i)
    return out


def audit(rows, history):
    """Check one row per assignment, including within-row and cross-environment reuse."""
    need(history.get("schema") == SCHEMA and history["rows"], "Missing historical index")
    current = [_assignment(r) for r in rows]
    need(current and len(current) == len({r["id"] for r in current}), "Empty or duplicate assignment id")
    targets = defaultdict(lambda: defaultdict(list))
    previous = defaultdict(lambda: defaultdict(list))
    for row in current:
        for field, value, label, i in _fields(row):
            targets[field][value].append([row["id"], row["env"], label, i])
    # Scan once without building an in-memory inverted index of every historical field.
    for row in history["rows"]:
        for field, value, label, i in _fields(row):
            if value in targets.get(field, {}):
                previous[field][value].append([row["id"], row["env"], label, i])
    hits = []
    counts = {}
    for field, index in sorted(targets.items()):
        internal = shared = 0
        for value, locations in sorted(index.items()):
            old = previous[field].get(value, [])
            if len(locations) > 1 or old:
                internal += int(len(locations) > 1)
                shared += int(bool(old))
                hits.append(dict(field=field, digest=value, new=locations, history=old))
        counts[field] = dict(occurrences=sum(map(len, index.values())), distinct=len(index),
                             shared_with_history=shared, repeated_in_new=internal)
    seed_hits = _seed_hits(current, history)
    gaps = {r["id"]: r["gaps"] for r in current if r["gaps"]}
    return dict(schema=SCHEMA, assignment_digest=digest(rows),
                history_digest=digest(history), assignments=len(current),
                ids={r["id"]: [r["env"], r["role"]] for r in current},
                scope="exact supplied fingerprints and listed Torch streams only",
                history_coverage=history["coverage"], history_gaps=history["gaps"],
                review_matches=history.get("review_matches"), archived_assignments=history.get("input_assignments"),
                replay_mismatches=len(history["replay_failures"]), assignment_gaps=gaps,
                counts=counts, matches=hits, seed_matches=seed_hits,
                status="review_collisions" if hits or seed_hits else "no_match_in_checked_inputs")


def check_seed_plan(rows, history):
    """Check proposed seeds before drawing. No input identity is implied by this check."""
    current = []
    for c in rows:
        row = _row(c["id"], c["env"], c["role"])
        if "initial" in c:
            _seed(row, "initial", c["initial"])
            _noise(row, c["noise"])
        if "ds" in c:
            _seed(row, "dataset", c["ds"])
            _fit(row, c["seed"], c.get("updates", 800))
            _seed(row, "teacher_sampling", 5_000_000+100*c["ds"], 8)
            _seed(row, "teacher_forcing", 5_000_017+100*c["ds"], 8)
        if "random" in c:
            _seed(row, "random_gate", c["random"])
        need(row["seeds"], "No proposed seed")
        current.append(row)
    need(current and len(current) == len({r["id"] for r in current}), "Empty or duplicate assignment id")
    return _seed_hits(current, history)


def verify_evaluation(row, horizon):
    """Require exact CPU reconstruction of the assigned input fields on the generation host."""
    from pde_wm.wave10.common import tensor_id
    parsed = _assignment(row)
    x, noise, fp, drive = _long_inputs(row["env"], dict(parsed["replay"], horizon=horizon))
    projected, compact = _project(x)
    parts = parsed["parts"]
    expected = dict(raw_bank=[tensor_id(x)], projected_bank=[compact], noise_bank=[tensor_id(noise)],
                    drive_bank=[tensor_id(drive)], forcing_bank=[tensor_id(fp)], projected=projected,
                    raw=[tensor_id(t) for t in x], noise_rows=[tensor_id(t) for t in noise],
                    drive_rows=[tensor_id(t) for t in drive])
    changed = [k for k, v in expected.items() if parts.get(k) != v]
    need(not changed, f"Input replay disagreement {row['id']} {changed}")
    return digest(expected)


def _project(x):
    """x has the native [N,1,64,64] storage layout of the dataset and veto inputs."""
    from pde_wm.wave10.common import tensor_id
    from pde_wm.wave10_galerkin import project
    import torch
    need(x.dtype == torch.float32 and tuple(x.shape[1:]) == (1, 64, 64), "Invalid native field format")
    compact = project(x[:, 0].double())
    return [tensor_id(t) for t in compact], tensor_id(compact)


def _dataset(roots, env, ds):
    from pde_wm.wave10.common import ENVS as names
    for root in roots:
        file = Path(root)/f"d{ds}"/f"{names[env]}_dataset.pt"
        if file.is_file():
            return file
    return None


def _read_starts(path, keys=SPLITS):
    import torch
    pack = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return {k: pack[k]["u"][:, 0].contiguous() for k in keys}


def project_training(row, bank_roots):
    """Add projections to a *new* training assignment only after verifying all raw rows."""
    from pde_wm.wave10.common import tensor_id
    path = _dataset(bank_roots, row["env"], row["ds"])
    need(path is not None, "Missing assigned training bank")
    result = {}
    for k, x in _read_starts(path).items():
        need([tensor_id(v) for v in x] == row["fingerprint"]["starts"][k], f"Training inputs changed {k}")
        result[k] = _project(x)[0]
    return dict(row, projected_splits=result)


def _short_starts(env, ds, n):
    """Replay the short-episode random draws only. Never take a PDE step.

    This must agree with every ordered raw start before a projected row is
    admitted. A library or generator change will yield a recorded gap.
    """
    import torch
    from pde_wm.envs.spectral_control_envs import build_env
    from pde_wm.wave10.common import ENVS as names, SPECS
    from scripts.generate_datasets import _sample_exploratory_actions
    cpu = torch.device("cpu")
    count, h, sensors, _, val = SPECS[env]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(ds)
        pde = build_env(names[env], resolution=64)

        def collect(total, mode="jump", observe=True):
            fields = []
            for start in range(0, total, 32):
                bs = min(32, total-start)
                fields.append(pde.sample_initial_state(bs, cpu))
                _sample_exploratory_actions(bs, h, 8, cpu)
                if env == "legacy":
                    pde.sample_forcing_params(bs, cpu)
                else:
                    pde.sample_forcing_schedule(bs, h, cpu, mode=mode)
                if observe:
                    for _ in range(h+1):
                        torch.randn(bs, sensors)
            return torch.cat(fields)

        splits = {"train_100": collect(count)}
        pairs = max(1, round(count*h*.05)//2)
        torch.randint(0, max(1, (count*h-2*pairs)//h), (pairs,))
        torch.randint(0, h, (pairs,))
        torch.randint(0, 2, (pairs, 8), dtype=torch.float32)
        splits["val_id"] = collect(val)
        for k in SPLITS[2:]:
            if k == "test_drift" and env == "legacy":
                continue
            mode = "drift" if k == "test_drift" else "jump"
            splits[k] = collect(n, mode)
            torch.randn(n, h+1, sensors)
            torch.rand(n, h+1, sensors)
            low = min(max(2, h//4), max(2, h+1-h//2))
            torch.randint(low, max(low+1, h+2-h//2), (n,))
            collect(n, mode, observe=False)
    return splits


def _long_inputs(env, spec):
    """CPU-only equivalent of the raw draw and _sample_forcing_and_noise for multi_jump."""
    import torch
    from pde_wm.envs.spectral_control_envs import build_env
    from pde_wm.wave10.common import ENVS as names, SPECS
    from pde_wm.wave10_galerkin import selectors
    _, _, sensors, scale, _ = SPECS[env]
    n, horizon, seed = spec["n"], spec["horizon"], spec["noise"]
    cpu = torch.device("cpu")
    initial = None
    with torch.random.fork_rng(devices=[]):
        pde = build_env(names[env], resolution=64)
        if "initial" in spec:
            torch.random.default_generator.manual_seed(spec["initial"])
            initial = pde.sample_initial_state(n, cpu)
        noise = scale*torch.randn(n, horizon+1, sensors, generator=torch.Generator().manual_seed(seed))
        torch.random.default_generator.manual_seed(seed+17)
        fp, _ = pde.sample_forcing_schedule(n, horizon, cpu, mode="multi_jump")
    return initial, noise, fp, selectors(fp)


def _mismatch(history, row, name, expected, got):
    if expected == got:
        return False
    history["replay_failures"].append(dict(id=row["id"], field=name, expected=expected, got=got))
    return True


def _supplement(history, bank_roots, replay, *, progress=False):
    from pde_wm.wave10.common import tensor_id
    import torch
    history["replay_runtime"] = dict(torch=str(torch.__version__), platform=sys.platform,
                                    threads=torch.get_num_threads(), redraw=bool(replay))
    early = {row["env"]: set(row["parts"]["raw"]) for row in history["rows"] if row["role"] == "early"}
    start = time.monotonic()
    for i, row in enumerate(history["rows"]):
        if progress and i % 32 == 0:
            print("Input replay", i, "of", len(history["rows"]), "elapsed", round(time.monotonic()-start, 1),
                  file=sys.stderr, flush=True)
        env, section, spec = row["env"], row["parts"], row.get("replay")
        if row["role"] == "legacy":
            path = _dataset(bank_roots, "legacy", 42)
            if not path and not replay:
                continue
            legacy = _read_starts(path, SPLITS[:4]) if path else _short_starts("legacy", 42, 64)
            # Some legacy fields already occur in early Jets. Match only the
            # extra unique ordered ids that the persistence preflight contributed.
            table = {tensor_id(x): x for values in legacy.values() for x in values}
            if not _mismatch(history, row, "missing_legacy", 0, len(set(section["raw"])-table.keys())):
                projected = _project(torch.stack([table[v] for v in section["raw"]]))[0]
                _parts(row, "projected", projected)
            continue
        if not spec:
            continue
        if "ds" in spec:
            path = _dataset(bank_roots, env, spec["ds"])
            if path:
                splits = _read_starts(path)
            elif replay:
                splits = _short_starts(env, spec["ds"], spec["n"])
            else:
                continue
            for k, x in splits.items():
                ids = [tensor_id(t) for t in x]
                expected = section.get("raw:"+k)
                if expected is None:
                    # Early dev receipts provide a pooled set rather than split labels.
                    if _mismatch(history, row, "outside_early:"+k, 0, len(set(ids)-early[env])):
                        continue
                elif _mismatch(history, row, "raw:"+k, digest(expected), digest(ids)):
                    continue
                if "raw_bank:"+k in section and _mismatch(
                        history, row, "raw_bank:"+k, section["raw_bank:"+k][0], tensor_id(x)):
                    continue
                projected, token = _project(x)
                _parts(row, "projected:"+k, projected)
                _parts(row, "projected_bank:"+k, token)
        if not replay:
            continue
        initial, noise, fp, drive = _long_inputs(env, spec)
        if initial is not None and not _mismatch(history, row, "raw_bank", section["raw_bank"][0], tensor_id(initial)):
            ids = [tensor_id(t) for t in initial]
            if not _mismatch(history, row, "raw", digest(section["raw"]), digest(ids)):
                projected, token = _project(initial)
                if "projected" in section:
                    _mismatch(history, row, "projected", digest(section["projected"]), digest(projected))
                else:
                    _parts(row, "projected", projected)
                    _parts(row, "projected_bank", token)
        if not _mismatch(history, row, "noise_bank", section["noise_bank"][0], tensor_id(noise)):
            _parts(row, "noise_rows", [tensor_id(t) for t in noise])
        if not _mismatch(history, row, "forcing_bank", section["forcing_bank"][0], tensor_id(fp)):
            if "drive_bank" in section:
                if _mismatch(history, row, "drive_bank", section["drive_bank"][0], tensor_id(drive)):
                    continue
            else:
                _parts(row, "drive_bank", tensor_id(drive))
            _parts(row, "drive_rows", [tensor_id(t) for t in drive])
    if history["replay_failures"]:
        history["gaps"].append("replay_mismatch_see_index")


def _risk_dev(history):
    """Conservative reservation of registered development recipes, without opening any job folder."""
    from scripts.run_wave10_risk import roster
    from pde_wm.wave10.common import tensor_id
    seen = set()
    groups = ("smoke", "exact", "trial", "labels", "calib", "factors", "refine", "valuelabels",
              "planningtrial", "planning", "gatetrial", "tune", "otrial", "oracle", "modepilot")
    for group in groups:
        for c in roster(group):
            spec = {k: c[k] for k in ("initial", "noise", "n", "horizon")}
            key = c["env"], *spec.values()
            if key in seen:
                continue
            seen.add(key)
            row = _row(f"risk_recipe/{group}/{c['env']}/{c['initial']}", c["env"], "risk_recipe")
            initial, noise, fp, drive = _long_inputs(c["env"], spec)
            projected, compact = _project(initial)
            _seed(row, "initial", c["initial"])
            _noise(row, c["noise"])
            if "random" in c:
                _seed(row, "random_gate", c["random"])
            _parts(row, "raw", [tensor_id(t) for t in initial])
            _parts(row, "projected", projected)
            _parts(row, "projected_bank", compact)
            _parts(row, "noise_rows", [tensor_id(t) for t in noise])
            _parts(row, "drive_rows", [tensor_id(t) for t in drive])
            for name, field in (("raw_bank", initial), ("noise_bank", noise), ("forcing_bank", fp), ("drive_bank", drive)):
                _parts(row, name, tensor_id(field))
            history["rows"].append(row)
    history["gaps"].append("risk_recipes_generated_locally_not_verified_against_job_receipts")


def save(path, data):
    """Publish a new, self-checking index. Existing files are never overwritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(history=data, sha256=digest(data))
    with path.open("xb") as f:
        with gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0, compresslevel=2) as gz:
            gz.write(json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())


def load_history(path):
    with gzip.open(path, "rb") as f:
        obj = json.load(f)
    need(obj["history"]["schema"] == SCHEMA and digest(obj["history"]) == obj["sha256"],
         "Changed or incompatible history index")
    return obj["history"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--packet", type=Path, default=PACKET)
    parser.add_argument("--index", type=Path, help="Read a previously built .json.gz instead of the archive")
    parser.add_argument("--out-index", type=Path, help="Write a new .json.gz index")
    parser.add_argument("--bank-root", type=Path, action="append", default=[],
                        help="Explicit historical data root with d<seed> children. Repeat as needed.")
    parser.add_argument("--replay", action="store_true", help="Replay missing old raw inputs and exogenous draws on CPU")
    parser.add_argument("--risk-dev", action="store_true", help="Reserve the registered risk development draws")
    parser.add_argument("--assignments", type=Path, help="JSON array of new input assignment metadata")
    parser.add_argument("--current-bank-root", type=Path, action="append", default=[],
                        help="Explicit input data root for new training projections")
    parser.add_argument("--out-report", type=Path, help="Write the input-only audit as a new JSON file")
    args = parser.parse_args(argv)
    if bool(args.assignments) != bool(args.out_report):
        parser.error("Use --assignments and --out-report together")
    if args.replay or args.risk_dev or args.bank_root or args.current_bank_root:
        import torch
        torch.set_num_threads(1)
    options = dict(replay=args.replay, bank_roots=args.bank_root, risk_dev=args.risk_dev)
    if args.index:
        history = load_history(args.index)
        if any(options.values()):
            enrich_history(history, **options, progress=True)
    else:
        history = build_history(args.archive, args.packet, **options, progress=True)
    if args.out_index:
        save(args.out_index, history)
    print(json.dumps(dict(history_sha256=digest(history), coverage=history["coverage"],
                          replay_mismatches=len(history["replay_failures"]), gaps=history["gaps"]), sort_keys=True))
    if args.assignments:
        rows = _read_json(args.assignments)
        if args.current_bank_root:
            rows = [project_training(r, args.current_bank_root) if "fingerprint" in r else r for r in rows]
        report = audit(rows, history)
        args.out_report.parent.mkdir(parents=True, exist_ok=True)
        with args.out_report.open("x", encoding="utf8") as f:
            json.dump(report, f, sort_keys=True, allow_nan=False, indent=2)
            f.write("\n")
        print(report["status"], len(report["matches"]), "matched fingerprints,",
              len(report["seed_matches"]), "seed-range links")
        if report["matches"] or report["seed_matches"]:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
