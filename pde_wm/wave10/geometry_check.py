"""Exact lattice identities and synthetic checks of the switched-jet actuators.

This module never opens data, trajectories or checkpoints. The independent
lattice uses integer translations and double-precision functions. The solver
checks use the repository's actual single-precision buffers.
"""
from __future__ import annotations

import math
from fractions import Fraction as F

import torch

from .forcing import feedback, geometry, load_map
from .harmonics import NAMES, coordinates
from .physical import maps
from .teaching import layout

SIDE = 64
K = 4
SHIFT = (16, -16)
F64 = torch.float64


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _enclose(pair, denominator=10**16):
    lo, hi = pair
    return (F(math.floor(lo * denominator), denominator),
            F(math.ceil(hi * denominator), denominator))


def _times(a, b):
    values = [x * y for x in a for y in b]
    return min(values), max(values)


def _plus(*terms):
    return tuple(map(sum, zip(*terms)))


def _atan_machin(n):
    # arctan(1/n), consecutive Taylor sums at odd and even truncations.
    terms = [F((-1)**j, (2*j + 1) * n**(2*j + 1)) for j in range(14)]
    return sum(terms), sum(terms[:-1])


def _pi():
    return _enclose(_plus(_times((16, 16), _atan_machin(5)),
                          _times((-4, -4), _atan_machin(239))))


def _sqrt(x):
    _check(x >= 0, "Nonnegative argument required")
    den = 10**16
    i = math.isqrt(math.floor(x * den**2))
    return F(i, den), F(i + 1, den)


def _cos(i, denominator=32):
    """Enclose cos(i*pi/denominator) by symmetry and the half-angle identity."""
    m = denominator
    i = min(i % (2*m), (-i) % (2*m))
    if 2*i > m:
        return _times((-1, -1), _cos(m-i,m))
    if 2*i == m:
        return (0, 0)
    if i == 0:
        return (1, 1)
    x = _times((F(1,2),)*2, _plus((1,1), _cos(i,m//2)))
    return _sqrt(x[0])[0], _sqrt(x[1])[1]


def _subtract(a,b):
    return a[0]-b[1], a[1]-b[0]


def _divide(a,b):
    _check(b[0]>0, "Non-positive denominator in a finite-grid certificate")
    return _times(a,(F(1)/b[1],F(1)/b[0]))


def _bell(i, sigma, pi):
    """Bound exp(-u) via exp(-u/128)^128 with 0 <= u/128 < 1."""
    z = [(F(2*i, SIDE) * p / sigma)**2 / 256 for p in pi]
    _check(0 <= z[0] <= z[1] < 1, "Alternating series bound needs a smaller step")
    lo, hi = _enclose(tuple(sum((-v)**j / math.factorial(j) for j in range(terms))
                            for v, terms in ((z[1],18), (z[0],17))))
    _check(lo > 0, "Unexpected lower bound")
    return _enclose((lo**128, hi**128))


def certified_overlaps():
    """Rational outward bounds on the *unnormalized* centered jet overlaps.

    All decisions are made before conversion to floating point. The finite
    sums are exact for the ideal 64-point torus, with no continuum assumption.
    """
    pi = _pi()
    def moments(sigma):
        g = [_bell(i, sigma, pi) for i in range(-32,32)]
        return {k:_times((F(1,64),)*2, _plus(*(
            _times(v, _cos(k*(j-32))) for j, v in enumerate(g)))) for k in (0,1,3,4,5,8,12,16)}
    g,b = moments(F(6,5)),moments(F(1,5))
    def raw(j,l):
        # Fourier moment of the unscaled y-carrier jet against cos(j*y+l*x).
        t = _plus(_times((F(9,20),)*2,g[j]),_times((F(1,2),)*2,_plus(g[abs(j-4)],g[j+4])))
        return _plus(_times(t,g[l]),_times((F(2,5),)*2, _times(b[j],b[l])))
    a,t,c = raw(4,0),raw(0,4),raw(1,1)
    _check(0 < t[0] <= t[1] < a[0] and c[0]>0, "Overlaps not separated")
    # Extremal leakage for equal and opposite signs of the two actuator totals.
    d = _plus(_times(a,a),_times(t,t))
    ab, cc = _times(a,t),_times(c,c)
    low = _divide(_times(cc,_subtract((1,1),_cos(4))),_subtract(d,ab))
    high = _divide(_times(cc,_plus((1,1),_cos(4))),_plus(d,ab))
    _check(0<low[0]<=low[1]<high[0], "Leakage bounds not separated")
    # Two invisible mixed fields tested on sufficient_grid.
    a8,b8,a12,b12 = raw(8,0),raw(0,8),raw(12,0),raw(0,12)
    det = _subtract(_times(_subtract(a,b8),_subtract(a,a12)),
                    _times(_plus(t,a8),_subtract(t,b12)))
    _check(det[0]>0, "Alias matrix lost rank")
    pairs = dict(axial=a, transverse=t, ratio=_divide(t,a), diagonal=c, minimum=low,
                 maximum=high, alias_determinant=det)
    return {k:[str(x) for x in _enclose(v,10**10)] for k,v in pairs.items()}


def grid():
    axis = torch.arange(SIDE, dtype=F64) * (2*math.pi/SIDE)
    return torch.meshgrid(axis, axis, indexing="ij")


def ideal_arrays():
    """Rebuild the ideal 64 x 64 lattice from two centered shapes and rolls."""
    y, x = grid()
    f = K*torch.stack((-(K*y).cos(),(K*y).sin(),-.5*(K*x).cos(),.5*(K*x).sin()))
    # Signed distances measured in integer grid spacings.
    z = ((torch.arange(SIDE, dtype=F64) + 32) % SIDE - 32)*(2*math.pi/SIDE)
    radius = z[:,None].square() + z[None,:].square()
    g = torch.exp(-radius / (2*1.2**2)) * (.45 + (K*z[:,None]).cos())
    g += .4 * torch.exp(-radius / (2*.2**2))
    g -= g.mean()
    g *= (1.6*K / math.sqrt(2)) / g.square().mean().sqrt()
    base = torch.stack((torch.roll(g,(0,8),(0,1)),torch.roll(g.T,(12,32),(0,1))))
    jets = torch.cat([torch.roll(base, (i*16,-i*16), (-2,-1)) for i in range(4)])
    return f.flatten(1).T.contiguous(), jets.flatten(1), g


def parity_basis():
    # Columns have unit Euclidean norm. Four equal entries per column.
    return torch.eye(2,dtype=F64).repeat(4,1)/2


def metric_projector(frame, metric):
    """Column convention. The row-vector map multiplies its transpose."""
    return frame @ torch.linalg.solve(frame.T @ metric @ frame, frame.T @ metric)


def arrays(pde):
    """Independent construction of the ideal 8x8 metric and 4x8 load map."""
    _check((pde.resolution,pde.action_dim,pde.kf)==(SIDE,8,K), "Unexpected spatial parameters")
    f, jets, centered = ideal_arrays()
    y, x = grid()
    a = (centered*(K*y).cos()).mean()
    b = (centered*(K*x).cos()).mean()
    e, o = (2*parity_basis()).T
    expected = K*torch.stack((-a*e, -b*o, (b*e-a*o)/2, 0*o))
    cross = f.T @ jets.T / SIDE**2
    _check(torch.allclose(cross,expected,atol=1.e-12,rtol=0.), "Phase coupling changed")
    period = pde.dt*pde.substeps
    alpha = .5 / SIDE**2
    u = period * jets
    h = alpha*u @ u.T + (.01/len(u))*torch.eye(len(u),dtype=F64)
    q = alpha*u.T @ torch.linalg.inv(h)
    m = period*f.T @ q
    return dict(f=f, jets=jets, axial=a, transverse=b, cross=cross, u=u, h=h, q=q, m=m)


def spectral_norm(a):
    return float(torch.linalg.matrix_norm(a, ord=2))


def verify_geometry(pde):
    d = arrays(pde)
    jets, h, m = d["jets"], d["h"], d["m"]
    e = parity_basis()
    p = e @ e.T
    work, info = geometry(pde,"cpu")
    qf, hf = maps(pde)
    hf = hf.double()
    prod = work["forcing_span"].double()
    mf = work["map"].double()
    _, sv, vt = torch.linalg.svd(mf,full_matrices=False)
    rel = sv / sv[0]
    realized = pde.ctrl_curls.double()
    ideal = jets.view_as(realized)
    # Project the forcing patterns in *field space* onto the column space of G^T.
    basis = torch.linalg.qr(jets.T,mode="reduced").Q
    f = d["f"]
    left = f - basis @ (basis.T @ f)
    fr = left.square().sum(0) / f.square().sum(0)
    operator = torch.linalg.qr(f,mode="reduced").Q
    overlap = torch.linalg.svdvals(basis.T @ operator)
    commutator = spectral_norm(p@h - h@p)
    _check(info["rank"]==2 and float(rel[2])<1.e-5, "Production rank changed")
    _check(spectral_norm(m @ (torch.eye(8,dtype=F64)-p))<1.e-12, "Ideal image is wrong")
    _check(commutator<1.e-12, "Cyclic symmetry changed")
    _check(float(overlap[0])<1., "Unexpected common field mode")
    _check(spectral_norm(prod-p)<2.e-5, "Production projector differs from lattice")
    error = realized-torch.roll(realized,(2,*SHIFT),(0,1,2))
    return dict(period=pde.dt*pde.substeps, reynolds=pde.reynolds,
                normalized_axial=float(d["axial"]), normalized_transverse=float(d["transverse"]),
                unscaled_cross=d["cross"].tolist(), ideal_singular=torch.linalg.svdvals(m).tolist(),
                production_singular=sv.tolist(), production_relative=rel.tolist(), rank=info["rank"],
                production_threshold=info["relative_cutoff"], commutator=commutator,
                physical_jet_rank=int(torch.linalg.matrix_rank(jets)),
                field_residual_fraction=fr.tolist(), field_principal_cosines=overlap.tolist(),
                jet_relative_error=float((realized-ideal).norm()/ideal.norm()),
                jet_cycle_relative_error=float(error.norm()/realized.norm()),
                parity_distance=spectral_norm(prod-p),
                exact_metric_distance=spectral_norm(metric_projector(e,h)-p),
                production_metric_distance=spectral_norm(metric_projector(vt[:2].T,hf)-prod),
                production_readout_distance=spectral_norm(qf.double()-d["q"]),
                production_map_distance=spectral_norm(mf-m),
                ideal_projector=p.tolist(), production_projector=prod.tolist())


def sensors(count):
    meta = dict(spatial_shape=(SIDE,SIDE), num_sensors=count, spatial_dim=2)
    return {**{name:layout(meta,name) for name in ("default","shifted")},
            **{name:coordinates(meta,name) for name in NAMES}}


def sample(matrix, sites):
    return matrix[sites[:,0]*SIDE + sites[:,1]]


def projections(operator, tol=1.e-10):
    _, singular, vt = torch.linalg.svd(operator,full_matrices=False)
    rank = int((singular>tol*singular[0]).sum())
    return rank, singular, vt[:rank].T @ vt[:rank]


def visibility(d, sites):
    """The samples here contain only the four forcing modes, not a mixed state."""
    m, h = d["m"], d["h"]
    design = sample(d["f"],sites)
    rank, singular, visible = projections(design)
    hidden = torch.eye(4,dtype=F64)-visible
    metric = m @ h @ m.T
    lost = hidden @ m
    scale = spectral_norm(m)
    # An absolute tolerance relative to the full map avoids amplifying roundoff.
    missing_rank = int((torch.linalg.svdvals(lost)>1.e-10*scale).sum())
    return dict(rank=rank,singular=singular.tolist(),unidentified_load_rank=missing_rank,
                lost_relative=spectral_norm(lost)/scale,
                explained=float(torch.trace(visible @ metric)/torch.trace(metric)),
                n=len(sites), coordinates=sites.tolist())


def damping(pde):
    """Exact discrete propagation of the four forcing modes in the passive subproblem."""
    rate = K**2/pde.reynolds
    ratio = (1-.5*rate*pde.dt)/(1+.5*rate*pde.dt)
    r = ratio**pde.substeps
    return r,(1-r)/rate


def drift_matrix(speed):
    def rotation(t):
        c,s = math.cos(t),math.sin(t)
        return torch.tensor([[c,-s],[s,c]],dtype=F64)
    return torch.block_diag(rotation(.25*speed),rotation(-.20*speed))


def history_map(pde, sites, speed, horizon):
    """Map initial phase coefficients to w_1,...,w_h samples, starting at rest."""
    _check(horizon>0, "A nonempty history is required")
    design = sample(ideal_arrays()[0],sites)
    r,g = damping(pde)
    op = torch.zeros_like(design)
    drift = drift_matrix(speed)
    rows = []
    for _ in range(horizon):
        op = r*op + g*design
        rows.append(op)
        design = design @ drift
    return torch.cat(rows)


def history_report(pde,sites,sigma,horizon=4):
    result = {}
    for speed in (0.,.5,1.,1.5,2.):
        op = history_map(pde,sites,speed,horizon)
        rank,sv,_ = projections(op)
        result[str(speed)] = dict(rank=rank,singular=sv.tolist(),
                                  condition=float(sv[0]/sv[-1]) if rank==4 else None,
                                  worst_ls_sd=float(sigma/sv[-1]) if rank==4 else None)
    return result


def field_average(w):
    """Orthogonal average of the four torus translations on the two spatial axes."""
    return sum(torch.roll(w,(16*i,-16*i),(-2,-1)) for i in range(4)) / 4


@torch.no_grad()
def advection_witness(pde):
    """A mode invisible to the group average creates a visible harmonic."""
    y,x = grid()
    w = torch.cos(3*y+x) + torch.cos(y-x)
    exact = .8*((4*y).cos() - (2*y+2*x).cos())
    a = w[None,None].float()
    src = torch.zeros_like(torch.fft.rfft2(a))
    adv = torch.fft.irfft2(pde._advection_and_force_hat(a,src))[0,0].double()
    acted = pde.step(a, torch.zeros((1,8)), forcing_params=None)[0,0].double()
    readout = (field_average(acted).flatten() @ arrays(pde)["q"]).norm()
    report = dict(initial_average_max=float(field_average(w).abs().max()),
                  advection_rms=float(adv.square().mean().sqrt()),
                  advection_error_max=float((adv-exact).abs().max()),
                  axial_amplitude=float(2*(adv*(4*y).cos()).mean()),
                  projected_next_state_rms=float(field_average(acted).square().mean().sqrt()),
                  projected_next_readout_norm=float(readout))
    _check(report["advection_error_max"]<1.e-4, "Unexpected advection term")
    _check(report["projected_next_readout_norm"]>1.e-3, "No coupling into actuator readout")
    return report


def phase_pair():
    # Opposite forcings, both annihilated by the Turb shifted lattice.
    return torch.tensor([[2*math.pi/3,0.,1.],[-math.pi/3,math.pi,1.]],dtype=F64)


def phase_coefficients(fp):
    y,x,a = fp.T
    return a[:,None]*torch.stack((y.cos(),y.sin(),x.cos(),x.sin()),dim=1)


@torch.no_grad()
def blind_history(pde, count, sigma, speed=0., horizon=6):
    """Passive trajectories from rest with opposite load parameters.

    The Gaussian decision bound is for this equiprobable pair alone. Numeric
    leakage of the single-precision solver is retained in the observation.
    """
    _check(sigma>0 and horizon>0, "Positive noise and history length required")
    loc = sensors(count)
    w = torch.zeros(2,1,SIDE,SIDE)
    actions = torch.zeros(2,8)
    fp = phase_pair()
    theta = phase_coefficients(fp)
    dy = torch.tensor([.25*speed,-.2*speed,0.],dtype=F64)
    histories = {key:[] for key in loc}
    for j in range(horizon):
        # This is an unwrapped representation of the nominal phase protocol.
        w = pde.step(w,actions,forcing_params=(fp+j*dy).float())
        for key,sites in loc.items():
            histories[key].append(pde.observe_sparse(w,count,noise_std=0.,sensor_coords=sites)[0])
    # Cancellation target at the first decision following h passive transitions.
    future = phase_coefficients(fp+horizon*dy)
    load = future @ load_map(pde).double()
    h = maps(pde)[1].double()
    d = .5*(load[0]-load[1])
    loss_scale = float(d @ h @ d)
    report = {}
    for key,frames in histories.items():
        hist = torch.cat(frames,dim=1).double()
        ideal = theta @ history_map(pde,loc[key],speed,horizon).T
        gap = float((hist[0]-hist[1]).norm())
        error = .5*math.erfc(gap/(2*math.sqrt(2)*sigma))
        report[key] = dict(observed_l2=gap,ideal_l2=float((ideal[0]-ideal[1]).norm()),
                           max_solver_error=float((hist-ideal).abs().max()),
                           bayes_sign_error=error,readout_risk_lower=2*error*loss_scale)
    return dict(horizon=horizon,speed=speed,sigma=sigma,initial_phases=fp.tolist(),
                condition="passive_from_rest",loads=load.tolist(),half_gap_squared_H=loss_scale,
                sensors=report)


def witness_fields(pde, count):
    """Two fields equal on cosine_grid, interchanged by one symmetry shift."""
    y,x = grid()
    invariant = .25*(4*y).cos()
    varying = 2*(4*y).sin()*(2*x).cos()
    sites = sensors(count)["cosine_grid"]
    noise = float(varying[sites[:,0],sites[:,1]].abs().max())
    _check(noise<1.e-12, "The constructed pair is visible")
    # On this grid all of the following values are exactly zero analytically.
    # Construct the second state by a roll to avoid arbitrary sine roundoff.
    varying[::8,:] = 0.
    varying[:,8::16] = 0.
    invariant[4::8,:] = 0.
    plus = (invariant+varying).float()
    minus = torch.roll(plus,SHIFT,(-2,-1))
    _check(float((minus.double()-(invariant-varying)).abs().max())<2.e-7, "Roundoff changed witness")
    fields = torch.stack((plus,minus))[:,None]
    y = pde.observe_sparse(fields,count,noise_std=0.,sensor_coords=sites)[0]
    _check(torch.equal(y[0],y[1]), "Unequal FP32 point observations")
    _check(torch.equal(fields[1],torch.roll(fields[0],SHIFT,(-2,-1))), "Broken translation")
    return fields,y,noise


def first_actions(pde,fields,scale):
    """The positive prototype defines a fixed proposal for *both* fields."""
    target = fields.flatten(1) @ maps(pde)[0]
    _check(float(target.abs().max())<1.2, "Clipping present in synthetic counterexample")
    op,_ = geometry(pde,"cpu")
    proposal = target[:1]
    a = torch.cat([torch.zeros_like(proposal),-scale*proposal,
                   -scale*feedback(proposal,"forcing_span",op),
                   -scale*feedback(proposal,"matched_norm",op)])
    return a,target


@torch.no_grad()
def pulse_experiment(pde,count,scale=.25,horizon=20):
    """Apply each pulse once, then use zero control with common external loads.

    A constant phase and a sign flip at k=11 coincide for the first 11
    transitions. Columns store absolute costs rather than percentage gains.
    """
    _check(horizon>0 and scale>0, "Invalid pulse protocol")
    fields,observations,noise = witness_fields(pde,count)
    actions,targets = first_actions(pde,fields,scale)
    n = len(actions)
    first = actions.repeat(4,1)
    idle = torch.zeros_like(first)
    w = fields.repeat_interleave(n,dim=0).repeat(2,1,1,1)
    fp = w.new_tensor([.7,1.1,1.]).repeat(len(w),1)
    step_costs = []
    for j in range(horizon):
        a = first if j==0 else idle
        if j==11:
            fp[2*n:,:2] += math.pi
        w = pde.step(w,a,forcing_params=fp)
        # Same field/effort convention, FP64 accumulation for small differences.
        c = .5*w.square().flatten(1).mean(1) + .01*a.square().mean(1)
        _check(bool(c.isfinite().all()), "Nonfinite synthetic response")
        step_costs.append(c.double().reshape(4,n))
    costs = torch.stack(step_costs,dim=2).cumsum(dim=2)
    _check(torch.equal(costs[:2,:,:11],costs[2:,:,:11]), "Future loads changed the common prefix")
    labels = ("zero","full","projected","matched")
    rows = {}
    for label,c in zip(("constant_plus","constant_minus","jump_plus","jump_minus"),costs):
        rows[label] = dict(cumulative={k:v.tolist() for k,v in zip(labels,c)},
                           full_minus_projected=(c[1]-c[2]).tolist(),
                           matched_minus_projected=(c[3]-c[2]).tolist())
    return dict(dt=float(pde.dt),substeps=int(pde.substeps),horizon=horizon,amplitude=scale,
                initial_phase=[.7,1.1,1.],phase_jump_at=11,observations=observations.tolist(),
                invisible_before_fp32=noise,
                readouts=targets.tolist(),actions={k:v.tolist() for k,v in zip(labels,actions)},
                scenarios=rows)


def leakage(pde):
    """Fourier work of a single jet increment. This excludes state cross terms."""
    d = arrays(pde)
    y,x = grid()
    low = torch.stack(((y+x).cos(),(y+x).sin())).flatten(1)
    high = torch.stack(((4*y).cos(),(4*y).sin(),(4*x).cos(),(4*x).sin())).flatten(1)
    # The same Fourier normalization applies to each of these sine/cosine pairs.
    low *= math.sqrt(2.)/SIDE**2
    high *= math.sqrt(2.)/SIDE**2
    e = parity_basis()
    z = torch.tensor([[1.,1.],[1.,-1.]],dtype=F64) @ e.T
    g = d["jets"]
    h = pde.ctrl_curls.double().flatten(1)
    proj = geometry(pde,"cpu")[0]["forcing_span"].double()
    residual = torch.eye(8,dtype=F64)-proj
    def rates(a):
        return (z @ a @ low.T).square().sum(-1)/(z @ a @ high.T).square().sum(-1)
    def gap(op):
        coeff = op @ h.T
        return spectral_norm(coeff @ residual)/spectral_norm(coeff)
    rate = rates(g)
    bounds = certified_overlaps()
    for item,value in zip(("minimum","maximum"),rate):
        lo,hi = [float(F(q)) for q in bounds[item]]
        _check(lo<=float(value)<=hi, "Squared leakage outside the rational enclosure")
    return dict(ideal_extreme_ratios=rate.tolist(),production_equal_opposite=rates(h).tolist(),
                production_equal_opposite_velocity=(8*rates(h)).tolist(),
                error_rms_operator=spectral_norm(g-h)/SIDE,
                low_dropped_relative=gap(low),high_dropped_relative=gap(high),
                raw_projector_inf_norm=float(proj.abs().sum(1).max()))


def mixed_aliases(pde,count):
    """Two invariant low-band sensor aliases outside the four-mode model."""
    y,x = grid()
    fields = torch.stack(((4*y).cos()+(4*y).sin()-(8*x).cos(), (4*x).cos()-(12*x).cos()))
    d = arrays(pde)
    points = sensors(count)["sufficient_grid"]
    x0 = fields.flatten(1)
    error = float(sample(x0.T,points).abs().max())
    ideal = x0 @ d["q"]
    _check(error<1.e-12, "Mixed fields no longer alias at the sensor sites")
    w = fields.float()[:,None]
    w[:,:,points[:,0],points[:,1]] = 0.
    obs = pde.observe_sparse(w,count,noise_std=0.,sensor_coords=points)[0]
    _check(float(obs.abs().max())==0., "Physical sensor alias changed")
    prod = w.flatten(1) @ maps(pde)[0] @ geometry(pde,"cpu")[0]["forcing_span"]
    singular = torch.linalg.svdvals(prod.double())
    _check(float(singular[-1])>1., "Two independent hidden loads are required")
    return dict(max_point_error=error, projected_loads=ideal.tolist(),
                production_loads=prod.tolist(), production_singular=singular.tolist(),
                max_noninvariant=float((fields-field_average(fields)).abs().max()))
