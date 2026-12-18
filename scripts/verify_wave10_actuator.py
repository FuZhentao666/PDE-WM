"""CPU checks for the Wave-10 actuator feedback identities and counterexamples.

Only synthetic fields and the repository's physical solvers are used. No data,
logged controls, GPU, training runs or checkpoints are needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pde_wm.envs.spectral_control_envs import build_env  # noqa: E402
from pde_wm.wave10.bank import effort, energy  # noqa: E402
from pde_wm.wave10.physical import maps  # noqa: E402
from pde_wm.wave10.teaching import layout  # noqa: E402

F64 = torch.float64
TASKS = (
    ("KS", "ks1d_burnin", 8),
    ("Jets", "ns2d_jets_switch", 36),
    ("Turb", "ns2d_turb_switch", 16),
    ("Original Jets", "ns2d_jets", 36),
)
FORCING = (.7, 1.1, 1.)
BOUND = 1.2


def check(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def design(pde):
    """Build independent double-precision coefficients from physical actuators."""
    raw = pde.actuator_basis if pde.spatial_dim == 1 else pde.ctrl_curls
    u = raw.double().flatten(1) * (float(pde.dt)*int(pde.substeps))
    m, n = u.shape
    alpha = (1. if pde.spatial_dim == 1 else .5)/n
    h = alpha*u @ u.T + (.01/m)*torch.eye(m, dtype=F64)
    q = alpha*u.T @ torch.linalg.inv(h)
    return u, h, q, alpha


def bilinear(a, h, b):
    return ((a @ h)*b).sum(-1)


def decompose(x, free, controlled, reading, scale, design_matrices):
    """Compare two physical steps from each current field using identical forcing."""
    u, h, q, alpha = design_matrices
    x, v, w = (t.double().flatten(1) for t in (x, free, controlled))
    reading = reading.double()
    c = reading.clamp(-BOUND, BOUND)
    a = -scale*c
    p = x @ q
    drift = (v-x) @ q
    response = a @ u
    r = w-v-response
    d = scale*(2-scale)*bilinear(c, h, c)
    l = 2*scale*bilinear(c, h, reading-c)
    e = 2*scale*bilinear(c, h, p-reading)
    t = 2*scale*bilinear(c, h, drift)
    rem = -alpha*(2*((v+response)*r).sum(-1) + r.square().sum(-1))
    reference = alpha*(v.square()-w.square()).sum(-1) - .01*a.square().mean(-1)
    direct_proxy = alpha*(x.square()-(x+response).square()).sum(-1) - .01*a.square().mean(-1)
    return dict(D=d, L=l, E=e, T=t, R=rem, proxy_saving=direct_proxy,
                true_saving=reference, residual=reference-(d+l+e+t+rem),
                proxy_residual=direct_proxy-(d+l+e))


def indices(pde, sensors):
    n = pde.n_grid if pde.spatial_dim == 1 else pde.resolution
    coords = layout(dict(spatial_shape=(n,)*pde.spatial_dim, num_sensors=sensors,
                         spatial_dim=pde.spatial_dim))
    return coords if pde.spatial_dim == 1 else n*coords[:, 0]+coords[:, 1]


def matrix_checks(pde, sensors):
    u, h, q, _ = design(pde)
    q0, h0 = maps(pde)
    margin = 2*h.diagonal()-h.abs().sum(1)
    # Orthogonal complement of the point-sensor rows on the whole field space.
    kernel_map = q.clone()
    kernel_map[indices(pde, sensors)] = 0.
    invisible = bilinear(kernel_map, h, kernel_map).sum() / bilinear(q, h, q).sum()
    rank = int(torch.linalg.matrix_rank(kernel_map))
    info = dict(period=pde.dt*pde.substeps, modes=len(h), grid_points=len(q), sensors=sensors,
                margin_min=float(margin.min()), max_offdiagonal=float((h-torch.diag(h.diagonal())).abs().max()),
                condition=float(torch.linalg.cond(h)), rank=int(torch.linalg.matrix_rank(u)),
                max_Q_error=float((q-q0.double()).abs().max()), max_H_error=float((h-h0.double()).abs().max()),
                instantaneous_invisible_rank=rank, geometric_fraction=float(invisible))
    check(info["margin_min"] > 0 and info["max_offdiagonal"] > 0, "Unexpected clipping geometry")
    check(info["max_Q_error"] < 2.e-6 and info["max_H_error"] < 1.e-6, "Map normalization changed")
    check(rank == len(h), "Witness geometry changed")
    return info


def invisible_pair(pde, sensors, cutoff=5):
    """Project actuator 1 onto the sensor nullspace in a low Fourier band."""
    d = pde.spatial_dim
    n = pde.n_grid if d == 1 else pde.resolution
    axis = torch.arange(n, dtype=F64)*(2*math.pi/n)
    phases = torch.arange(1, cutoff+1, dtype=F64)[:, None]*axis
    cols = torch.cat((torch.ones(1, n, dtype=F64), torch.cos(phases), torch.sin(phases)))
    cols = cols/cols.norm(dim=1, keepdim=True)
    b = (cols if d == 1 else torch.kron(cols, cols))[1:].T
    loc = indices(pde, sensors)
    u = design(pde)[0]
    modes = b.T @ u[0]
    c = b[loc]
    null = torch.eye(len(modes), dtype=F64)-torch.linalg.pinv(c) @ c
    projected = null @ modes
    # A fixed relative cutoff avoids reporting tiny roundoff singular values.
    projected_rank = int(torch.linalg.matrix_rank(u @ b @ null, rtol=1.e-8))
    x = b @ projected
    check(x.norm() > 1.e-8, "Degenerate nullspace")
    x = x / x.square().mean().sqrt()
    numerical = float(x[loc].abs().max())
    check(numerical < 1.e-9, "Ill-conditioned witness")
    x[loc] = 0.  # Remove roundoff explicitly, before the production FP32 step.
    fields = torch.stack((x, -x)).view(2, 1, *((n,)*d)).float()
    y = pde.observe_sparse(fields, sensors, noise_std=0.)[0]
    check(torch.equal(y, torch.zeros_like(y)), "Sensors differ")
    return fields, dict(band=cutoff, dimension=b.shape[1], rank=int(torch.linalg.matrix_rank(c)),
                        invisible_control_rank=projected_rank,
                        max_before_clear=numerical, max_after_clear=float(y.abs().max()),
                        max_absolute_field=float(fields.abs().max()), rms=float(fields.square().mean().sqrt()))


def dynamics(pde, x, a):
    f = x.new_tensor(FORCING).expand(len(x), -1).contiguous() if pde.spatial_dim == 2 else None
    return pde.step(x, a, forcing_params=f)


def candidate_pair(pde, fields):
    choices = fields.new_zeros(3, pde.action_dim)
    choices[0, 0], choices[1, 0] = .25, -.25
    x, a = fields.repeat_interleave(3, 0), choices.repeat(2, 1)
    future = dynamics(pde, x, a)
    cost = (energy(future)+effort(a)).double().reshape(2, 3)
    gap = cost[:, 0]-cost[:, 1]
    check(cost.isfinite().all() and gap[0] > 0 and gap[1] < 0, "Ranking did not reverse")
    check(cost.argmin(1).tolist() == [1, 0], "A signed action must beat zero in each state")
    regret = cost-cost.amin(dim=1, keepdim=True)
    return dict(action_order=["+0.25 e1", "-0.25 e1", "zero"], rows=["x", "-x"],
                post_transition_cost=cost.tolist(), plus_minus_gap=gap.tolist(),
                best_shared_regret=float(regret.mean(0).min()),
                best_binary_regret=float(regret[:, :2].mean(0).min()),
                worst_state_regret_lower_bound=float(regret.mean(0).min()))


def drift_case(pde):
    """Hold the field fixed across all refinements of a task."""
    n = pde.n_grid if pde.spatial_dim == 1 else pde.resolution
    origin = torch.zeros(1, 1, *((n,)*pde.spatial_dim))
    return -.25*dynamics(pde, origin, origin.new_zeros(1, pde.action_dim))


def drift_check(pde, x):
    mats = design(pde)
    # Exact algebra uses double precision. Match the executed FP32 control by
    # recovering the effective unsaturated reading from the actual action.
    p = x.double().flatten(1) @ mats[2]
    check(p.abs().max() < BOUND, "Expected no clipping on the drift test")
    a = (-.5*p).float()
    v = dynamics(pde, x, torch.zeros_like(a))
    w = dynamics(pde, x, a)
    parts = decompose(x, v, w, -2*a.double(), .5, mats)
    raw = energy(v)-energy(w)-effort(a)
    check(raw < 0 and parts["true_saving"] < 0 and parts["proxy_saving"] > 0, "No proxy reversal")
    check(parts["residual"].abs() < 1.e-13, "Decomposition failed")
    return dict(**{k: float(t.item()) for k, t in parts.items()},
                physical_fp32_saving=float(raw.item()), max_effective_p_error=float((p+2*a).abs().max()))


def exact_examples():
    """Two 2D algebraic counterexamples, a two-step plant and an information shift."""
    h = torch.tensor([[2., 1.], [1., 2.]], dtype=F64)
    p = torch.tensor([2., 0.], dtype=F64)
    clipped = p.clamp(-BOUND, BOUND)
    optimal = torch.tensor([BOUND, .4], dtype=F64)
    gap = bilinear(p-clipped, h, p-clipped)-bilinear(p-optimal, h, p-optimal)
    bad_h = torch.tensor([[1., 2.], [2., 5.]], dtype=F64)
    bad_p = torch.tensor([3., -1.], dtype=F64)*BOUND
    c = bad_p.clamp(-BOUND, BOUND)
    harmful = 2*bilinear(c, bad_h, bad_p)-bilinear(c, bad_h, c)
    # x+ = (x1+a, 4*x1+x2), cost = ||x+||^2 + .01 a^2.
    x = torch.tensor([1., -8.], dtype=F64)
    zero = x.clone()
    dynamics_matrix = torch.tensor([[1., 0.], [4., 1.]], dtype=F64)
    controlled, baseline, local = 0., 0., []
    for _ in range(2):
        a = -.5*x[0].item()/1.01
        free = dynamics_matrix @ x
        x = free + x.new_tensor([a, 0.])
        zero = dynamics_matrix @ zero
        j = float(x @ x) + .01*a**2
        controlled += j
        baseline += float(zero @ zero)
        local.append(float(free @ free)-j)
    # The first action is hidden-state revealing in training and independent
    # in deployment. The current observation equals theta with probability .75.
    rows = {}
    for role in ("teacher", "deployed"):
        mse, saving, oracle, signal_mse = 0., 0., 0., 0.
        for theta in (-1., 1.):
            for signal in (-1., 1.):
                for previous in (-1., 1.):
                    probability = (.75 if theta == signal else .25)*.5
                    probability *= .5 if role == "deployed" else float(previous == -theta)
                    predicted, sensor_only = -previous, .5*signal
                    mse += probability*(predicted-theta)**2
                    signal_mse += probability*(sensor_only-theta)**2
                    saving += probability*(theta*predicted-.25*predicted**2)
                    oracle += probability*(theta*sensor_only-.25*sensor_only**2)
        rows[role] = dict(history_mse=mse, history_saving=saving,
                          sensor_only_mse=signal_mse, sensor_only_saving=oracle)
    return dict(box_gap=float(gap), non_dominant_saving=float(harmful),
                horizon=dict(local_savings=local, actual_saving=baseline-controlled,
                             J_pi=controlled, J_zero=baseline), information_shift=rows)


def audit_task(name, sensors):
    nominal = build_env(name)
    fields, construction = invisible_pair(nominal, sensors)
    drift = drift_case(nominal)
    checks = {}
    for refine in (1, 2, 4):
        pde = build_env(name)
        pde.dt /= refine
        pde.substeps *= refine
        check(abs(pde.dt*pde.substeps-nominal.dt*nominal.substeps) < 1.e-12, "Period changed")
        checks[str(refine)] = dict(dt=pde.dt, substeps=pde.substeps, pair=candidate_pair(pde, fields),
                                   drift=drift_check(pde, drift))
    return dict(environment=name, matrix=matrix_checks(nominal, sensors),
                construction=construction, refinements=checks)


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


@torch.no_grad()
def report():
    files = [Path(__file__).resolve(), ROOT/"pde_wm/envs/spectral_control_envs.py",
             *(ROOT/"pde_wm/wave10"/f"{n}.py" for n in ("physical", "bank", "teaching"))]
    return dict(scope="Synthetic one-step fields and algebra, no benchmark trajectories.",
                device="cpu", torch_version=str(torch.__version__), forcing_2d=list(FORCING),
                files={p.relative_to(ROOT).as_posix(): digest(p) for p in files},
                algebra=exact_examples(), tasks={t: audit_task(name, m) for t, name, m in TASKS})


def draw(data, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    ink, accent, other, muted = "#182e42", "#006d73", "#b54220", "#526579"
    cmap = LinearSegmentedColormap.from_list("signed", [other, "#f9f7ec", accent])
    with plt.rc_context({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False,
                         "axes.spines.bottom": False, "text.color": ink, "font.size": 10,
                         "xtick.color": muted, "ytick.color": muted}):
        fig = plt.figure(figsize=(12.8, 7.1), facecolor="white")
        grid = fig.add_gridspec(2, 3, height_ratios=(1., 1.22), left=.066, right=.98, bottom=.132,
                                top=.80, wspace=.235, hspace=.41)
        fig.text(.026, .948, "Identical sensor values can conceal opposite control decisions",
                 size=18, weight="bold", va="center")
        fig.text(.027, .895, "Synthetic fields  ·  One physical control period  ·  Both states give zero at every sensor",
                 size=11, color=muted)
        for j, (task, name, count) in enumerate(TASKS[:3]):
            pde = build_env(name)
            fields, _ = invisible_pair(pde, count)
            ix = indices(pde, count)
            top = fig.add_subplot(grid[0, j])
            top.set_axis_off()
            top.set_title(f"{task}   ·   {count} sensors", fontsize=12, fontweight="bold", pad=9)
            peak = float(fields.abs().max())
            for k, title in enumerate((r"$x$", r"$-x$")):
                ax = top.inset_axes([.005+.515*k, .085, .47, .87])
                x = fields[k, 0]
                if pde.spatial_dim == 1:
                    ax.fill_between(range(len(x)), x, 0., where=x >= 0, color=accent, alpha=.16)
                    ax.fill_between(range(len(x)), x, 0., where=x <= 0, color=other, alpha=.16)
                    ax.axhline(0., c=muted, lw=.65)
                    ax.plot(x, c=ink, lw=1.25)
                    ax.set(xlim=(-4, len(x)+3), ylim=(-peak*1.05, peak*1.05))
                    sx, sy = ix, x[ix]
                else:
                    n = len(x)
                    ax.imshow(x.numpy(), cmap=cmap, vmin=-peak, vmax=peak, interpolation="nearest")
                    ax.set(xlim=(-2, n+1), ylim=(n+1, -2))
                    sx, sy = ix % n, ix // n
                ax.scatter(sx, sy, marker="o", facecolor="white", edgecolor=ink, s=13, linewidths=.75,
                           zorder=5, clip_on=False)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_xlabel(title, fontsize=11, color=ink, labelpad=5)
            ax = fig.add_subplot(grid[1, j])
            r = data["tasks"][task]["refinements"]["1"]["pair"]
            cost = torch.tensor(r["post_transition_cost"], dtype=F64)
            savings = 100*(cost[:, 2:]-cost[:, :2])/cost[:, 2:]
            limit = float(savings.abs().max())*1.36
            ax.set_ylim(-limit, limit)
            ax.set_xlim(-.52, 1.52)
            ax.axhline(0, color=ink, lw=.9)
            ax.grid(axis="y", ls=":", color="#bcc8d0", lw=.8)
            ax.tick_params(length=0)
            ax.set_axisbelow(True)
            ax.set_xticks([0, 1], [r"$x$", r"$-x$"], size=12)
            for k, color in enumerate((accent, other)):
                bars = ax.bar([i+(k-.5)*.34 for i in range(2)], savings[:, k].numpy(),
                              color=color, width=.315)
                for bar in bars:
                    height = bar.get_height()
                    positive = height >= 0
                    ax.annotate(f"{height:+.2f}" if limit < 2 else f"{height:+.1f}",
                                xy=(bar.get_x()+bar.get_width()/2., height),
                                xytext=(0, 3 if positive else -3), textcoords="offset points",
                                ha="center", va="bottom" if positive else "top", color=color,
                                fontsize=9.5, fontweight="bold")
            if j == 0:
                ax.set_ylabel("Saving vs zero action (%)", labelpad=7, color=ink)
            ax.set_title("One-step physical saving", pad=8, color=muted, fontsize=10)
        keys = [Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
                       markeredgecolor=ink, label="Sensor"),
                Patch(facecolor=accent, label=r"Action $+0.25\,e_1$"),
                Patch(facecolor=other, label=r"Action $-0.25\,e_1$")]
        fig.legend(handles=keys, loc="lower center", bbox_to_anchor=(.5, .010),
                   ncol=3, columnspacing=2.6, frameon=False, fontsize=11)
        fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=.16)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT/"results/wave10_archive/actuator")
    ap.add_argument("--figure", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    result = report()
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out/"verification.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                                              encoding="utf-8")
    if args.figure:
        draw(result, args.out/"indistinguishable.png")
    for task, info in result["tasks"].items():
        row = info["refinements"]["1"]
        print(task, f"margin={info['matrix']['margin_min']:.6g}",
              f"J(+)-J(-)={row['pair']['plus_minus_gap']}",
              f"best shared regret={row['pair']['best_shared_regret']:.6g}",
              f"drift saving={row['drift']['true_saving']:.6g}")


if __name__ == "__main__":
    main()
