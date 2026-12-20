"""Recheck the portable training receipts without loading models or test outcomes."""
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path


BASE = Path(__file__).resolve().parents[1] / "results" / "wave10_risk"
ROOT = BASE / "exchange_refits"


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def test_training_only():
    a = json.loads((ROOT / "audit.json").read_bytes())
    assert a["scope"] == "closed training only"
    assert set(a["files"]) == {"teachers.csv", "models.csv", "attempts.json.gz"}
    for name, expected in a["files"].items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == expected
    assert sha256((BASE / "exchange_registration/physical.json").read_bytes()).hexdigest() == a["physical"]
    report = a["report"]
    assert report["status"] == "no_match_in_checked_inputs"
    assert not report["assignment_gaps"] and not report["replay_mismatches"]
    for name, n in (("raw",52736),("projected",52736),("drive_rows",16384),("noise_rows",16384)):
        r = report["counts"][name]
        assert r["occurrences"] == r["distinct"] == n and not r["shared_with_history"]
    log = json.loads(gzip.decompress((ROOT / "attempts.json.gz").read_bytes()))
    t, m = read("teachers"), read("models")
    assert len(log) == len({r["job"] for r in log}) == a["jobs"] == a["attempts"] == 192
    assert len(t) == len({(r["block"], r["variant"], r["shard"]) for r in t}) == 1536
    assert len(m) == len({(r["block"], r["setting"]) for r in m}) == 256
    assert len({r["block"] for r in log}) == 64
    assert not a["missing_timers"]
    assert math.isclose(sum(r["attempts"][0]["seconds"] for r in log), a["timed_seconds"])
    for r in log:
        attempt, = r["attempts"]
        assert attempt["git"] == a["training"] and attempt["state"] == "complete"
        assert attempt["job"] == r["job"] and attempt["parent_exit"]["code"] == 0
        assert attempt["configuration"] == digest(r["config"]) and r["config"] == r["summary"]["config"]
        ts = [q for q in t if q["job"] == r["job"]]
        ms = [q for q in m if q["job"] == r["job"]]
        assert len(ts) == 8 and {q["setting"] for q in ms} == ({"base","layout"} if r["variant"] == "base"
                                                              else {r["variant"]})
        for x, y in zip(ts, r["summary"]["teachers"], strict=True):
            assert all(x[k] == str(y[k]) for k in ("alarm","valid","invalid","sha","shard","input_id","stream_id"))
            assert digest(y["fields"]) == x["stream_id"]
            assert digest({k:y["fields"][k] for k in ("action","clean","work","z","energy","valid")}) == x["common"]
            assert int(x["valid"]) + int(x["omitted_frames"]) == 256 * 193
            assert int(x["failed_paths"]) == int(x["alarm"]) >= int(x["invalid"])
        for x in ms:
            model = r["summary"]["models"][x["setting"]]
            assert int(x["valid"]) == model["n_valid"] == sum(int(q["valid"]) for q in ts)
            assert int(x["updates"]) == model["trace"][-1]["update"] == 800
            assert int(x["resumed"]) == model["resumed_at"] == 0
            assert x["identity"] == digest([r["config"],x["setting"],[q["stream_id"] for q in ts],
                                             model["hashes"]["header"]])
            for name in ("contrast", "fir", "header"):
                assert x[name] == digest(model["hashes"][name])
            assert x["mapping"] == (digest(model["hashes"]["map"]) if x["setting"] == "layout" else "")
    for name in ("contrast", "fir", "common", "stream_id"):
        rows = t if name in ("common", "stream_id") else m
        assert len({r[name] for r in rows}) == len(rows) == a["coverage"][name]["unique"]
    assert Counter(Counter(r["input_id"] for r in t).values()) == {3:512}
    assert len({(r["block"], r["shard"], r["input_id"]) for r in t}) == 512
    assert [sum(int(r[k]) for r in t) for k in ("valid","omitted_frames","failed_paths","invalid")] == [
        75885223, 5465, 226, 215]
