"""Audit the periodic sensing panel and reconstruct two-frame effects with NumPy."""
import argparse
import json
import gzip
import hashlib
from pathlib import Path

import numpy as np

if __package__:
    from . import risk_tables as rt
    from . import risk_registration as rr
    from . import risk_work as rw
else:
    import risk_tables as rt
    import risk_registration as rr
    import risk_work as rw

REVISION = "78bb08eb3b45a5449c08dc49074d84700c917f18"
ARMS = ("cos","sin","mixed0","mixed1","task","turn","turn_rev","interlace","interlace_rev")
PAIRS = (("cos","sin"),("sin","cos"),("mixed0","mixed1"),("mixed1","mixed0"))


def fingerprint(x):
    a = np.asarray(x)
    h = hashlib.sha256(str((a.dtype, a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def validate_geometry(g, m):
    loc = g["sites"]
    c, s, a, b = [np.asarray(loc[k]) for k in ARMS[:4]]
    z = np.concatenate([c, s], 0)
    rt.require(z.shape == (2*m, 2) and len(set(map(tuple, z.tolist()))) == 2*m and
               np.array_equal((c+4)%64, s), "phase sites")
    mid = np.arange(m) % 2 == 0
    rt.require(np.array_equal(a, np.where(mid[:, None], c, s)) and
               np.array_equal(b, np.where(mid[:, None], s, c)), "clock assignment")
    y, x = z.T*np.pi/8.
    u = np.stack([-4*np.cos(y), 4*np.sin(y), -2*np.cos(x), 2*np.sin(x)], 1)
    cut = np.arange(2*m) < m
    masks = [cut, np.tile(mid, 2)==cut]
    gram = u.T @ u
    np.testing.assert_allclose(u, g["design"], atol=1.e-12)
    np.testing.assert_allclose(gram, g["gram"], atol=1.e-10)
    for j, idx in enumerate(masks):
        for subset in (idx, ~idx):
            rt.require(np.linalg.matrix_rank(u[subset], tol=1.e-9)==[2,4][j], "instantaneous rank")
            if j:
                np.testing.assert_allclose(2*u[subset].T @ u[subset], gram, atol=1.e-10)
    projection = np.linalg.pinv(u).T
    w = projection @ g["task"]
    np.testing.assert_allclose(projection, g["coefficient"], atol=2.e-12)
    np.testing.assert_allclose(w, g["weights"], atol=2.e-12)
    return np.stack([w*np.where(k, 1., -1.)[:, None] for k in masks])


def moments(x, mask):
    n, d = x["diff_moment"].shape[:2]
    m = mask.shape[1]
    i, j = np.tril_indices(m)
    mat = np.empty((n, d, m, m))
    mat[..., i, j] = mat[..., j, i] = x["diff_moment"]
    expected = np.stack([np.einsum("...ij,ij->...", mat, w @ w.T)/32 for w in mask], axis=1)
    np.testing.assert_allclose(expected, x["penalty"], rtol=1.e-9, atol=3.e-12, equal_nan=True)
    mean = x["ordered"].mean(2)
    np.testing.assert_allclose(mean, x["penalty"]+x["center"][:,None], rtol=1.e-9, atol=3.e-12, equal_nan=True)
    counts = [x[k] for k in ("increase", "decrease", "undefined", "same")]
    rt.require(all((v>=0).all() for v in counts) and (sum(counts)==499).all(), "missing adjacent pairs")
    return expected


def provenance(root, m):
    p = Path(root)
    obj = json.loads(gzip.decompress((p/"scan"/"ledger.json.gz").read_bytes()))
    rt.require(rr.digest(obj)==m["ledger_sha"] and m["revision"]==REVISION and
               m["periods"]==1920000, "wrong panel")
    schedule = dict(zip(ARMS, [[k] for k in ARMS[:5]]+[list(a) for a in PAIRS], strict=True))
    rt.require(m["schedules"]==schedule, "readout schedule")
    old = json.loads((p/"factors"/"manifest.json").read_bytes())
    parent = {(j["config"]["env"],j["config"]["fit"]): j for j in old["jobs"] if j["config"]["variant"]=="base"}
    heads, inputs, starts = {}, set(), set()
    for name, size in (("scfit",6), ("scpilot",2), ("sceval",24)):
        group = obj[name]
        rt.require(group["revision"]==REVISION and len(group["jobs"])==size and
                   any(v.split()[0]=="0" for v in group["exits"].values()), "closure or revision")
        for i, v in enumerate(group["jobs"]):
            q = v["info"]
            c = q["config"]
            rw.check_attempt(dict(v, config=c), REVISION)
            att = v["attempts"][-1]
            rt.require(att["parent_exit"]["pid"]==att["pid"] and att["parent_exit"]["code"]==0 and
                       v["job"]==f"{name}_{i:04d}_{att['configuration'][:10]}", "index or PID")
            e, j = c["env"], c["fit"]
            old = parent[e, j]
            rt.require(c["role"]=="scan_development" and c["stage"]==name and c["variant"]=="base"
                       and c["backend"]=="cpu" and [c["ds"],c["seed"]]==old["fit"], "source")
            if name=="scfit":
                rt.require(len(q["streams"])==8 and (e,j) not in heads and set(q["heads"])==set(ARMS),
                           "training size")
                rt.require(len({k["stream"] for k in q["streams"]})==8 and
                           [r["seed"] for r in q["streams"]]==[5000000+c["ds"]*100+t for t in range(8)],
                           "training labels")
                rt.require(len({x["rows"] for x in q["heads"].values()})==1 and
                           max(x["normal_equation_residual"] for x in q["heads"].values())<1.e-9 and
                           len({q["heads"][k]["level"] for k in ARMS[5:]})==1 and
                           len({x["coefficients"] for x in q["heads"].values()})==1, "unequal fits")
                g = m["geometry"][e]
                for k, y in g["sites"].items():
                    rt.require(fingerprint(np.asarray(y, np.int64))==q["hashes"]["sites"][k], "site hash")
                for k, h in q["hashes"]["geometry"].items():
                    rt.require(fingerprint(np.asarray(g[k], np.float64))==h, "geometry hash")
                heads[e,j] = att, rr.digest(q["hashes"])
                continue
            a, ident = heads[e,j]
            rt.require(c["parent"]==dict(job=a["job"], attempt=a["attempt"], revision=REVISION,
                                        records=a["records"], summary=a["summary"], config=a["configuration"])
                       and q["identity"]==ident and tuple(c["arms"])==ARMS, "weights")
            rt.require(q["input_id"]==old["inputs"] and q["solver"]==old["solver"] and
                       all(c[k]==old["config"][k] for k in ("initial","noise")) and
                       all(q["observed"][k]==old["hashes"][k] for k in ("sites","antenna","readout")),
                       "changed inputs")
            rt.require(c["horizon"]==(20 if name=="scpilot" else 500) and c["n"]==16 and
                       q["check"]["periods"]==c["n"]*10*c["horizon"], "evaluation budget")
            if name=="sceval":
                starts.update(q["starts"])
                inputs.add((e,j,c["start"]))
    rt.require(len(starts)==384 and inputs=={(e,j,s) for e in rt.ENV for j in range(3)
                                             for s in range(0,64,16)}, "incomplete inputs")
    return obj


def ledger_rows(obj):
    for key in ("scfit","scpilot","sceval"):
        for j in obj[key]["jobs"]:
            q = j["info"]
            c = q["config"]
            a = j["attempts"]
            data = dict(group=key, job=j["job"], env=c["env"], fit=c["fit"], ds=c["ds"],
                        start=c.get("start"), n=c["n"], h=c["horizon"], attempts=len(a),
                        seconds=sum(t["seconds"] for t in a), periods=q.get("check",{}).get("periods"))
            if key=="scfit":
                for k in ARMS:
                    head = q["heads"][k]
                    yield dict(data, head=k, rows=head["rows"], parameters=head["coefficients"],
                               fit_seconds=head["seconds"], train_mse=head["expected_train_mse"],
                               teacher_alert_or_failure=sum(t["alarm_or_failure"] for t in q["streams"]),
                               teacher_nonfinite=sum(t["nonfinite"] for t in q["streams"]))
            else:
                yield dict(data, head=None, rows=None, parameters=None, fit_seconds=None, train_mse=None,
                           teacher_alert_or_failure=None, teacher_nonfinite=None)


def pair(a, b, env, metric):
    rt.require(a.shape==b.shape==(3,64), "paired panel")
    v = a-b
    ok = np.isfinite(v)
    means = v.mean(1)
    estimate, lo, hi = rt.interval(means, rt.weights(3, 1702073))
    return dict(env=env, metric=metric, mean=estimate, lo=lo, hi=hi,
                fit0=means[0], fit1=means[1], fit2=means[2],
                higher=int(((v>0)&ok).sum()), lower=int(((v<0)&ok).sum()),
                tied=int(((v==0)&ok).sum()), invalid=int((~ok).sum()))


def summaries(e, x, chronology, geometry):
    jobs = sorted((k["info"]["config"]["fit"], k["info"]["config"]["start"], j)
                  for j,k in enumerate(chronology))
    idx = np.array([j for _,_,j in jobs])
    rt.require([(f,t) for f,t,_ in jobs]==[(f,t) for f in range(3) for t in range(0,64,16)],
               "block shape")
    x = {k:v[idx] for k,v in x.items()}
    m = 16 if e=="turb" else 36
    penalty = moments(x, validate_geometry(geometry, m))
    rt.require(x["gain"].shape==(12, 5, len(ARMS), 16), "arm count")
    rt.require(x["selection_ms"].shape==(12,500,len(ARMS)) and
               np.isfinite(x["selection_ms"]).all() and np.all(x["selection_ms"]>=0), "selector time")
    np.testing.assert_array_equal(x["zero"], np.broadcast_to(x["zero"][:,:,:1], x["zero"].shape))
    np.testing.assert_allclose(x["target0"], x["initial_label"][:,None].repeat(len(ARMS),1),
                               atol=3.e-6, rtol=3.e-5)
    np.testing.assert_allclose(x["executed0"], -.25*np.clip(x["pred0"], -1.2, 1.2),
                               atol=1.e-7, rtol=0.)
    good = [j["info"]["check"] for j in chronology]
    rt.require(int(x["invalid_numerator"][:, -1].sum())==sum(q["invalid"] for q in good)
               and int(x["alarm"][:, -1].sum())==sum(q["alarm"] for q in good)
               and int((x["probe_bad"]>0).sum())==sum(q["nonfinite_probe"] for q in good),
               "recorded exceptions")
    summary, bystart, differences, mechanism = [], [], [], []
    for i, key in enumerate(ARMS):
        z = x["selection_ms"][:,:,i]
        for j, h in enumerate(rt.ENDS):
            row = rt.evaluate(lambda name: x[name][:,j,i], h)
            summary.append(dict(env=e, arm=key, channels=m, sites=m*(1+(i>=5)),
                                heads=1+(i>=5), h=h, **row,
                                probe_mse=x["probe_mse"][:,i].mean() if h==500 else None,
                                feedback_mse=x["feedback_mse"][:,i].mean() if h==500 and not row["invalid"] else None,
                                selector_median_ms=np.median(z) if h==500 else None,
                                selector_p95_ms=np.quantile(z,.95) if h==500 else None,
                                cap_rate=x["cap"][:,i].sum()/(192*500*8) if h==500 else None,
                                motion_mse=x["jitter"][:,i].mean() if h==500 else None))
    def block(k):
        a = x[k]
        return a[:,-1] if a.ndim==4 else a
    def average_orders(a):
        return [a[:,p:p+2].mean(1).reshape(3,64) for p in (7,5)]
    for k in ("gain","cost","effort","probe_mse","feedback_mse"):
        a, b = average_orders(block(k))
        if k=="feedback_mse":
            ok = block("valid")
            a[~ok[:,7:9].all(1).reshape(3,64)] = np.nan
            b[~ok[:,5:7].all(1).reshape(3,64)] = np.nan
        differences.append(pair(a,b,e,k))
    differences.append(pair(penalty[:,1].reshape(3,64),penalty[:,0].reshape(3,64),e,"stale_penalty"))
    for j in range(12):
        for pos in range(16):
            key = dict(env=e, fit=j//4, start=16*(j%4)+pos)
            for i, arm in enumerate(ARMS):
                item = dict(key, arm=arm)
                for k in ("gain","zero","cost","valid","negative","alarm","invalid_numerator",
                          "invalid_reference","effort","nonzero","probe_mse","feedback_mse","probe_bad",
                          "first_physical","first_latent","first_reference","first_invalid",
                          "first_invalid_reference"):
                    item[k] = block(k)[j,i,pos]
                bystart.append(item)
            a, b = penalty[j,:,pos]
            center = x["center"][j,pos]
            mechanism.append(dict(key, center=center, turn=a, interlace=b, diff=b-a,
                                  mse_turn=a+center, mse_interlace=b+center,
                                  **{k:int(x[k][j,pos]) for k in ("increase","decrease","same","undefined")}))
    return summary, differences, bystart, mechanism


def review(root, out):
    m, x = rt.panel(root, "scan")
    ledger = provenance(root, m)
    tables = {k:[] for k in ("methods", "paired", "starts", "stale")}
    for e in rt.ENV:
        chronology = [v for v in ledger["sceval"]["jobs"] if v["info"]["config"]["env"]==e]
        data = {k[len(e)+1:]: y for k,y in x.items() if k.startswith(e+"_")}
        for key, rows in zip(tables, summaries(e, data, chronology, m["geometry"][e]), strict=True):
            tables[key].extend(rows)
    tables["work"] = list(ledger_rows(ledger))
    for name, rows in tables.items():
        rt.write_table(Path(out)/("scan_"+name+".csv"), rows)
        print(name, len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    review(args.root, args.out)
