"""Check and summarize the archived data and fitting jobs of the released study."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from paper.wave10.review import risk_registration as reg

ROOT = Path(__file__).resolve().parents[1] / "results" / "wave10_risk"
need = reg.need


def verify(root):
    meta = root/"registration"
    reg.verify(meta, release=True)
    reference = json.loads((meta/"release.json").read_bytes())["proof"]["groups"]
    claims = json.loads((meta/"inputs.json").read_bytes())["claims"]
    logs = json.loads(gzip.decompress((root/"confirmation"/"training.json.gz").read_bytes()))
    result = {}
    need(set(logs)=={"deposit","retrain"}, "training groups")
    for task in ("deposit","retrain"):
        log = logs[task]
        plan = json.loads((meta/(task+".json")).read_bytes())["jobs"]
        need(reg.digest([(z["job"], z["attempts"]) for z in log]) == reference[task], "receipt mismatch")
        wall = 0.
        attempts = 0
        for i,(r,c) in enumerate(zip(log,plan,strict=True)):
            a = r["attempts"][-1]
            label = f"{task}_{i:04d}_{reg.digest(c)[:10]}"
            need(r["job"] == a["job"] == label and a["configuration"] == reg.digest(c)
                 and a["state"] == "complete" and a["git"] == reg.REV
                 and a["parent_exit"]["code"] == 0 and a["parent_exit"]["pid"] == a["pid"]
                 and a["summary"] == reg.sha(r["summary"].encode()), "changed training receipt")
            wall += sum(t["seconds"] for t in r["attempts"])
            attempts += len(r["attempts"])
            s = json.loads(r["summary"])
            identity = claims[f"refit_{c['env']}_{c['block']:02d}"]
            need(s["config"] == c, "unassigned fit")
            if task == "deposit":
                need(s["anchor"]["anchor_id"] == identity["anchor"], "basis identity")
                continue
            need(identity["model_files"] == s["models"] and identity["anchor"] == s["anchor"]
                 and identity["stream"] == s["stream"] == reg.digest([q["stream_id"] for q in s["teaching"]]),
                 "changed weights or stream")
            need(len(s["teaching"]) == 8, "teaching shards")
            v = result.setdefault(c["env"],Counter())
            for j, q in enumerate(s["teaching"]):
                need((q["env"], q["ds"], q["anchor_id"], q["split"], q["training_seed"]) ==
                     (c["env"], c["ds"], s["anchor"], "train_100", 5000000+100*c["ds"]+j),
                     "wrong teacher input")
                need(q["n"] == 256 and q["horizon"] == 192 and
                     0 <= q["nonfinite"] <= q["physical"] <= q["n"] and
                     0 <= q["usable"] <= q["n"]*q["horizon"], "bad training count")
                v.update({k:q[k] for k in ("n","physical","nonfinite","usable")})
                v["masked"] += q["n"]*q["horizon"]-q["usable"]
                v["teacher_seconds"] += s["times"]["teacher"+str(j)]
            v["fits"] += 1
        result[task] = dict(attempts=attempts, jobs=len(log), process_hours=wall/3600)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    print(json.dumps(verify(p.parse_args().root), indent=2))
