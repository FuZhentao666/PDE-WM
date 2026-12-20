"""Receipt checks for completed, released study panels. Never used for progress checks."""
import hashlib
import json
from pathlib import Path
import torch
from pde_wm.wave10.common import sha

ROOT = Path("outputs/wave10_risk")


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def success(path,strict=False):
    """A worker success followed by abnormal termination remains an attempt."""
    state=read(path/"status.json") if (path/"status.json").exists() else {}
    done=path/"parent_exit.json"
    result=read(done) if done.exists() else None
    if state.get("state")!="complete" or (path/"abnormal.json").exists():
        return False
    if result is None:
        return not strict
    return result["code"]==0 and state["pid"]==result["pid"]


def entries(folder, expected=None):
    """Check the entire roster before yielding any outcomes."""
    plan = read(folder/"plan.json")
    group, revision = plan["group"], plan["git"]
    assert group == folder.name and (expected is None or revision == expected)
    assert len({digest(c) for c in plan["jobs"]}) == len(plan["jobs"]) > 0
    labels = [f"{group}_{i:04d}_{digest(c)[:10]}" for i,c in enumerate(plan["jobs"])]
    assert set(labels) == {x.parent.name for x in folder.glob("*/config.json")}
    receipts = []
    for label, c in zip(labels, plan["jobs"]):
        path = folder/label
        assert read(path/"config.json") == c
        chain = sorted(path.glob("attempt_*"))
        assert chain
        attempts = []
        for j, trial in enumerate(chain):
            assert trial.name == f"attempt_{j:03d}"
            launch = read(trial/"launch.json")
            status = read(trial/"status.json") if (trial/"status.json").exists() else {}
            assert launch["git"] == revision
            if status:
                assert status["git"] == revision and status["configuration"] == digest(c)
                assert status["pid"] == launch["pid"] and int(status["card"]) == launch["gpu"]
                assert status["attempt"] == trial.name and status["job"] == label
            strict=c.get("role")=="confirmation"
            assert success(trial,strict)==(trial==chain[-1])
            for name in ("parent_exit","abnormal"):
                if (trial/(name+".json")).exists():
                    status[name]=read(trial/(name+".json"))
            attempts.append(status)
        assert sha(trial/"records.pt") == status["records"] and sha(trial/"summary.json") == status["summary"]
        receipts.append((c, trial, attempts))
    return receipts


def records(trial):
    return torch.load(trial/"records.pt", map_location="cpu", weights_only=True)
