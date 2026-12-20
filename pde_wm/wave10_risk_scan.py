"""Clocked sensing on the old paired panel. All exposures are fixed before observing a field."""
from __future__ import annotations

import time
import torch

from pde_wm import wave10_risk_transfer as g
from pde_wm.wave10 import common, fir, design, harmonics, teaching, physical, observer
from pde_wm.wave10_risk_io import ROOT, digest, entries, read, records

STATIC = ("cos", "sin", "mixed0", "mixed1", "task")
SCAN = {"turn": ("cos", "sin"), "turn_rev": ("sin", "cos"),
        "interlace": ("mixed0", "mixed1"), "interlace_rev": ("mixed1", "mixed0")}
SCHEDULE = {**{k: (k,) for k in STATIC}, **SCAN}
ROLE = "scan_development"


def roster(name, parent=None):
    def item(e, i):
        ds, seed = g.FITS[i]
        return dict(role=ROLE, fit=i, env=e, ds=ds, seed=seed, backend="cpu", variant="base")
    if name == "scfit":
        assert parent is None
        return [dict(item(e, i), stage=name, n=2048, horizon=192, precision="float64 fit, float32 weights")
                for e in ("turb", "jets") for i in range(3)]
    assert name in ("scpilot", "sceval") and len(parent) == 40
    src = entries(ROOT / "scan17" / "scfit", parent)
    assert [c for c, _, _ in src] == roster("scfit")
    fits = {}
    for c, f, chain in src:
        a = chain[-1]
        assert a["parent_exit"]["code"] == 0 and a["pid"] == a["parent_exit"]["pid"]
        fits[c["env"], c["fit"]] = dict(job=f.parent.name, attempt=f.name, revision=parent,
                                         records=a["records"], summary=a["summary"], config=digest(c))
    old = {(c["env"], c["fit"]): c for c in g.panel.config("factors") if c["variant"] == "base"}
    jobs = []
    pilot = name == "scpilot"
    for e in ("turb", "jets"):
        for start in ([16] if pilot else range(0, 64, 16)):
            for i in range(1 if pilot else 3):
                q = old[e, i]
                assert q["n"] == 64 and q["horizon"] == 500
                jobs.append(dict(item(e, i), stage=name, parent=fits[e, i], arms=list(SCHEDULE),
                                 bank_n=64, bank_horizon=500, initial=q["initial"], noise=q["noise"],
                                 n=16, start=start, horizon=20 if pilot else 500,
                                 precision="complex128 solver, float32 FIR"))
    return jobs


def mix(a, b, axis):
    assert a.shape == b.shape and a.shape[axis] % 4 == 0
    size = [1] * a.ndim
    size[axis] = -1
    even = (torch.arange(a.shape[axis]) % 2 == 0).view(size)
    return torch.where(even, a, b), torch.where(even, b, a)


def sites(meta):
    cos, sin = [harmonics.coordinates(meta, j + "_grid") for j in ("cosine", "sine")]
    assert len(torch.cat([cos, sin]).unique(dim=0)) == 2 * len(cos)
    a, b = mix(cos, sin, 0)
    return dict(cos=cos, sin=sin, mixed0=a, mixed1=b)


def basis():
    return torch.fft.irfft2(g.S.embed(g.S.forcing_basis(), 64), norm="forward")


def geometry(coords, readout):
    """Maps from an ordered union of sites to coefficients and one-period task targets."""
    F = basis()
    A = {k: F[:, p[:, 0], p[:, 1]].T for k, p in coords.items() if k in STATIC[:4]}
    U = torch.cat([A["cos"], A["sin"]])
    G = U.T @ U
    ranks = [int(torch.linalg.matrix_rank(A[k], atol=1.e-10, rtol=0.)) for k in STATIC[:4]]
    assert ranks == [2, 2, 4, 4]
    for k in ("mixed0", "mixed1"):
        torch.testing.assert_close(2 * A[k].T @ A[k], G, rtol=1.e-12, atol=1.e-12)
    M = U @ torch.linalg.inv(G)
    L = F.flatten(1) @ readout.double()
    p = A["cos"].T @ M[:len(U)//2]
    torch.testing.assert_close(p, torch.diag(U.new_tensor([1, 0, 1, 0])), atol=1.e-12, rtol=0.)
    return dict(design=U, gram=G, coefficient=M, task=L, weights=M @ L)


def partitions(v):
    """Rows encode which sites measured the newer field in the two forward scan orders."""
    m = v.shape[-1] // 2
    assert m * 2 == v.shape[-1] and m % 4 == 0
    turn = torch.arange(2*m) < m
    interlace = turn == (torch.arange(2*m) % 2 == 0)
    return torch.stack([turn, interlace])


def stale(z, target, weights):
    """Offline, noiseless two-frame fits on the common zero path, both scan orders."""
    a, b = z[:-1].double(), z[1:].double()
    mask = partitions(a)[:, None, None]
    # Use both actual orders and independently evaluate their difference-of-squares identity.
    left = torch.where(mask, b, a) @ weights
    right = torch.where(mask, a, b) @ weights
    t = target[1:].double()
    errors = torch.stack([(left-t).square().mean(-1), (right-t).square().mean(-1)], dim=1)
    shift = .5 * (torch.where(mask, b-a, a-b) @ weights)
    half = shift.square().mean(-1)
    center = (.5 * (a+b) @ weights - t).square().mean(-1)
    torch.testing.assert_close(errors.mean(1), center[None] + half, atol=3.e-12, rtol=2.e-10, equal_nan=True)
    return dict(order_mse=errors, penalty=half, center=center)


def lagged(clean, other, controls, level):
    """Same latest-frame head for every label. Odd lags came from the complementary panel."""
    assert clean.shape == other.shape and controls.shape[:2] == (len(clean), clean.shape[1]-1)
    u = controls.double()
    previous = fir.ACTION_SCALE * torch.cat((torch.zeros_like(u[:, :1]), u), 1)
    def stack(x):
        entry = torch.cat((x.double()/level.double(), torch.ones_like(x[..., :1]).double(), previous), -1)
        return fir._windows(entry, fir.TAPS)[0].unflatten(-1, (fir.TAPS, entry.shape[-1]))
    now, alt = stack(clean), stack(other)
    use = (torch.arange(fir.TAPS-1, -1, -1) % 2 == 0).view(1, 1, -1, 1)
    return torch.where(use, now, alt).flatten(-2)


@torch.no_grad()
def alternate(data, other, noise, level):
    """Use the historical FIR corruption law, feature scaling, intercept and ridge."""
    clean, valid = data["clean"], data["valid"]
    n, t, sensors = clean.shape
    assert other.shape == clean.shape and data["work"].shape == (n, t, 8)
    assert valid.shape == (n, t) and valid.dtype == torch.bool and t >= 2
    assert not (~valid[:, :-1] & valid[:, 1:]).any() and valid.any()
    count, d = int(valid.sum()), fir.TAPS * (sensors + 9)
    xx = torch.zeros(d, d, dtype=torch.float64)
    xy, yy = xx.new_zeros(d, 8), xx.new_zeros(8, 8)
    xm, ym = xx.new_zeros(d), xx.new_zeros(8)
    size = max(1, 4096//t)
    for i in range(0, n, size):
        b = slice(i, i+size)
        x = lagged(clean[b], other[b], data["action"][b], level)[valid[b]]
        y = data["work"][b][valid[b]].double()
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise FloatingPointError("Nonfinite prefix")
        xx.addmm_(x.T, x)
        xy.addmm_(x.T, y)
        yy.addmm_(y.T, y)
        xm += x.sum(0)
        ym += y.sum(0)
    a, b, mean = fir._augment(xx/count, xy/count, xm/count, sensors, 8, fir.TAPS, noise/float(level))
    target = ym/count
    cov = a - torch.outer(mean, mean)
    cov = .5*(cov + cov.T)
    cross = b - torch.outer(mean, target)
    system = cov.clone()
    system.diagonal().add_(fir.RIDGE)
    weight = torch.cholesky_solve(cross, torch.linalg.cholesky(system))
    bias = target - mean @ weight
    net = fir.FIR(sensors)
    net.weight.copy_(weight)
    net.bias.copy_(bias)
    net.level.copy_(level)
    mse = yy/count - torch.outer(target, target) - 2*cross.T @ weight + weight.T @ cov @ weight
    residual = (system @ weight - cross).abs().max()
    assert residual < 1.e-9 and torch.isfinite(mse).all() and all(torch.isfinite(x).all() for x in net.buffers())
    report = dict(rows=count, features=len(mean), target_dim=len(target), level=float(level),
                  coefficients=weight.numel()+bias.numel(), expected_train_mse=float(mse.diagonal().mean()),
                  normal_equation_residual=float(residual))
    return net.eval().requires_grad_(False), report


def inputs(c):
    env, ds = c["env"], c["ds"]
    anchor = common.load(common.base(env, ds) / "anchor.pt")
    assert common.ident(common.hashes(anchor["anchor"])) == anchor["id"]
    meta = anchor["info"]["meta"]
    loc = sites(meta)
    loc["task"] = design.positions(meta, "task_grid", env, ds)
    payload, stream = [], []
    for j in range(8):
        teacher = common.load(teaching.file_for(env, ds, j))
        m, x = teacher["meta"], teacher["fields"]
        assert m["training_seed"] == 5000000 + 100*ds + j and m["anchor_id"] == anchor["id"]
        assert m["split"] == "train_100" and (m["n"], m["horizon"], m["schedule"]) == (256, 192, "multi_jump")
        assert m["stream_id"] == common.ident(common.hashes(x))
        row = {k: x[k] for k in ("work", "action", "valid")}
        for k in ("task", "cos", "sin"):
            name = dict(task="task", cos="cosine", sin="sine")[k] + "_grid"
            row[k] = design.attached(env, ds, j, name, m["stream_id"])
        row["mixed0"], row["mixed1"] = mix(row["cos"], row["sin"], -1)
        assert int((~row["valid"][:, -1]).sum()) == m["physical"]
        stream.append(dict(input=m["input_id"], stream=m["stream_id"], seed=m["training_seed"],
                           shard=j, measurements=common.hashes(row), nonfinite=m["nonfinite"],
                           alarm_or_failure=m["physical"]))
        payload.append(row)
    full = {k: torch.cat([d[k] for d in payload]) for k in payload[0]}
    assert full["valid"].shape == (2048, 193)
    pde = common.environment(meta)
    head = dict(sites=teaching.layout(meta), readout=physical.maps(pde)[0], curls=pde.ctrl_curls)
    return full, loc, head, float(meta["noise_std"]), dict(anchor=anchor["id"], streams=stream)


def fit(c):
    tic = time.perf_counter()
    full, loc, head, sigma, proof = inputs(c)
    shapes = geometry(loc, head["readout"])
    clean = torch.cat([full[k][full["valid"]] for k in ("cos", "sin")], -1)
    level = clean.double().square().mean().sqrt().clamp_min(.01).float()
    assert torch.isfinite(level) and float(level) > 0.
    model = dict(sites=loc, header=head, geometry=shapes)
    info = {}
    for key, recipe in SCHEDULE.items():
        now = time.perf_counter()
        data = dict(clean=full[recipe[0]], **{k: full[k] for k in ("action", "work", "valid")})
        net, q = (fir.fit(data, sigma) if len(recipe)==1 else alternate(data, full[recipe[1]], sigma, level))
        assert q["rows"] == int(full["valid"].sum()) and q["normal_equation_residual"] < 1.e-9
        info[key] = dict(q, seconds=time.perf_counter()-now)
        model[key] = net.state_dict()
        print("finished head", key, info[key]["seconds"], flush=True)
    report = dict(config=c, **proof, noise=sigma, heads=info, elapsed=time.perf_counter()-tic,
                  hashes={k: common.hashes(d) for k, d in model.items()})
    return model, report


def policy(key, t):
    recipe = SCHEDULE[key]
    other = {a: b for b, a in SCAN.items()}
    head = key if len(recipe)==1 or t % 2 == 0 else other[recipe[::-1]]
    assert SCHEDULE[head][0] == recipe[t % len(recipe)]
    return head, SCHEDULE[head][0]


def nets(model):
    result = {}
    for k in SCHEDULE:
        net = fir.FIR(len(model["sites"]["cos"]))
        net.load_state_dict(model[k])
        net.eval().requires_grad_(False)
        result[k] = net
    return result


def reset(model):
    return [observer.Causal(model[k]) for k in SCHEDULE]


@torch.no_grad()
def simulate(c, heads, data):
    op, u, force, maps, native, eps, meta = data
    assert tuple(c["arms"]) == tuple(SCHEDULE) and torch.equal(native, heads["header"]["sites"])
    models = nets(heads)
    feedback, probe = reset(models), reset(models)
    r, n, h = len(SCHEDULE), c["n"], c["horizon"]
    zero, w = u, u[None].repeat(r, 1, 1, 1)
    threshold = op.energy(u)[0].clamp_min(1.) * 100.
    prev = torch.zeros(r, n, 8)
    coords = heads["sites"]
    readout = heads["header"]["readout"]
    union = torch.cat([coords[k] for k in ("cos", "sin")])
    output = {}
    start = time.perf_counter()
    for t in range(h):
        physical_now = op.physical(w).float()
        common_state = op.physical(zero)
        updates, timings, reference_est = [], [], []
        for j, key in enumerate(SCHEDULE):
            head, mode = policy(key, t)
            loc = coords[mode]
            y = physical_now[j][:, loc[:, 0], loc[:, 1]] + eps[t]
            assert y.shape == eps[t].shape
            clock = time.perf_counter()
            feedback[j].observer = models[head]
            updates.append(g.proposal(feedback[j], "fir", "base", None, y, t, prev[j]))
            timings.append((time.perf_counter()-clock)*1000.)
            # Separate memory. Only zero was applied on this trajectory.
            z = common_state[:, loc[:, 0], loc[:, 1]].float() + eps[t]
            probe[j].observer = models[head]
            reference_est.append(probe[j].update(t, z, torch.ones_like(z), torch.zeros_like(prev[j]))[1])
        prop, direction, latent, bad = (torch.stack(v) for v in zip(*updates))
        state = torch.cat([zero, w.flatten(0, 1)], 0)
        src = force[t].repeat(1+r, 1, 1)
        src[n:] += g.S.linear_combination(prop.flatten(0, 1), maps, 64)
        evolved = g.advance(op, state, src, meta["solver"]["substeps"])
        zero, w = evolved[:n], evolved[n:].view(r, n, 64, 33)
        prev = prop.float()
        energy, reference = op.energy(w)[0], op.energy(zero)[0]
        cost = energy + .01 * prop.square().mean(-1)
        bad |= ~torch.isfinite(cost)
        # No truth enters either sensor-only reader.
        fields = dict(direction=direction, target=physical_now.flatten(2) @ readout,
                      probe=torch.stack(reference_est), common=common_state.flatten(1) @ readout.double(),
                      union=common_state[:, union[:, 0], union[:, 1]], executed=prop, cost=cost,
                      energy=energy, zero=reference, bad=bad, latent=latent,
                      physical=~torch.isfinite(energy) | (energy > threshold),
                      reference=~torch.isfinite(reference) | (reference > threshold),
                      selection_ms=torch.tensor(timings, dtype=torch.float64))
        for k, v in fields.items():
            output.setdefault(k, []).append(v.clone())
        if t == 0:
            torch.testing.assert_close(physical_now[0], common_state.float(), rtol=0., atol=0.)
            for j, k in enumerate(SCHEDULE):
                loc = coords[policy(k, t)[1]]
                actual = physical_now[j][:, loc[:, 0], loc[:, 1]]
                index = loc[:, 0]*64 + loc[:, 1]
                torch.testing.assert_close(actual, common_state.float().flatten(1)[:, index], rtol=0., atol=0.)
        if (t+1) % 50 == 0 or t+1 == h:
            print("period", t+1, "time", round(time.perf_counter()-start, 3), flush=True)
    return {k: torch.stack(v) for k, v in output.items()}


def audit(c, x):
    h, n, r = c["horizon"], c["n"], len(SCHEDULE)
    d = x["direction"]
    assert x["executed"].shape == d.shape == x["probe"].shape == (h, r, n, 8)
    assert x["target"].shape == d.shape and x["common"].shape == (h, n, 8)
    assert x["selection_ms"].shape == (h, r) and (x["selection_ms"] >= 0.).all()
    torch.testing.assert_close(x["cost"], x["energy"]+.01*x["executed"].square().mean(-1), equal_nan=True)
    assert (x["executed"].abs() <= .3000001).all()
    torch.testing.assert_close(d[0], x["probe"][0], atol=2.e-6, rtol=2.e-5, equal_nan=True)
    torch.testing.assert_close(x["target"][0], x["common"][0].float().expand_as(d[0]),
                               atol=3.e-6, rtol=3.e-5)
    good = ~x["bad"]
    assert torch.equal(x["executed"][good], (-.25*d[good].clamp(-1.2, 1.2)).double())
    return dict(invalid=int(x["bad"].any(0).sum()), invalid_reference=int((~x["zero"].isfinite()).any(0).sum()),
                alarm=int((x["physical"] | x["latent"] | x["reference"][:, None]).any(0).sum()),
                nonfinite_probe=int((~x["probe"].isfinite()).any(-1).any(0).sum()),
                periods=(1+r)*n*h)


def fetch(c):
    p = c["parent"]
    root = ROOT / "scan17" / "scfit"
    path = root / p["job"] / p["attempt"]
    assert path.parent.parent == root and path.resolve().is_relative_to(root.resolve())
    m = read(path / "status.json")
    assert m["state"] == "complete" and m["git"] == p["revision"]
    assert m["records"] == p["records"] == common.sha(path / "records.pt")
    assert m["summary"] == p["summary"] == common.sha(path / "summary.json")
    q = read(path / "summary.json")
    assert m["configuration"] == p["config"] == digest(q["config"])
    assert q["config"]["stage"] == "scfit"
    for k in ("role", "env", "fit", "ds", "seed"):
        assert c[k] == q["config"][k]
    model = records(path)
    assert q["hashes"] == {k: common.hashes(v) for k, v in model.items()}
    assert all(torch.equal(v, model["geometry"][k]) for k, v in
               geometry(model["sites"], model["header"]["readout"]).items())
    return model, q


def execute(c, target):
    assert c["role"] == ROLE and c["backend"] == "cpu" and c["variant"] == "base"
    assert (c["ds"], c["seed"]) == g.FITS[c["fit"]]
    if c["stage"] == "scfit":
        return fit(c)
    assert c["stage"] in ("scpilot", "sceval")
    tic = time.perf_counter()
    model, info = fetch(c)
    data = g.physical_inputs(c, model["header"])
    x = simulate(c, model, data)
    check = audit(c, x)
    x.update(stale(x["union"], x["common"], model["geometry"]["weights"]))
    return x, dict(config=c, check=check, **data[-1], identity=digest(info["hashes"]),
                   elapsed=time.perf_counter()-tic)
