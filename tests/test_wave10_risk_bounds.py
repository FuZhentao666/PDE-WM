"""Independent tests of signed risk labels, analytic support and calibration.

The flow reference is a real-space spectral integration with an explicit
high-order step. The rational bounds reader uses no numerical libraries.
"""
from fractions import Fraction as F
from itertools import combinations, product
import math

import numpy as np
import pytest

from paper.wave10.review import risk_bounds as rb


def problem(n, clock):
    # Saturated feedback on nonlinear, nonautonomous rational dynamics.
    def step(i, x, u):
        return (2*x[0]+x[1]+(-1)**i*F(1,4)+u, x[0]*x[1]*F(1,10)-F(i,5)-2*u)

    def energy(x):
        return (x[0]**2+x[1]**2)/4

    def fee(u):
        return F(u*u,8)

    def rollout(x, start, commands):
        charges, states = [], []
        for i, u in enumerate(commands, start):
            y = step(i, x, u)
            states.append(y if clock == "post" else x)
            charges.append(energy(states[-1])+fee(u))
            x = y
        return sum(charges), states

    x0 = F(1,2), F(-1,4)
    x = x0
    history, rows, efforts, increments = [], [], [], []
    zero = rollout(x0, 0, [0]*n)[0]
    previous = zero
    for t in range(n):
        u = min(F(1,2),max(-F(1,2),-x[0]/2))
        history.append(u)
        efforts.append(fee(u))
        direct = rollout(x0, 0, history+[0]*(n-t-1))[0]
        increments.append(direct-previous)
        previous = direct
        _, free = rollout(x, t, [0]*(n-t))
        _, paid = rollout(x, t, [u]+[0]*(n-t-1))
        row = []
        for z, v in zip(free, paid, strict=True):
            d = v[0]-z[0], v[1]-z[1]
            row.append((energy(z), energy(v), (z[0]*d[0]+z[1]*d[1])/2, energy(d)))
        rows.append(row)
        x = step(t, x, u)
    return rows, efforts, previous, zero, increments


@pytest.mark.parametrize("clock", ["post","pre"])
@pytest.mark.parametrize("n", [1,2,7])
def test_prefix_cost_differences_and_ledger(clock, n):
    rows, efforts, paid, free, increments = problem(n, clock)
    for m in (1,2,4,n,n+1):
        x = rb.ledger(rows, efforts, m, clock=clock)
        assert x["closure"] == x["absolute"] == 0
        assert x["control"] == paid and x["untreated"] == free
        assert x["total_D"] == paid-free
        for i, a in enumerate(x["pulses"]):
            assert a["D"] == a["T"]-a["S"] == increments[i]
            assert a["T"] == a["signed"]+a["squared"]
            assert a["norm_only"][0] <= a["D"] <= a["norm_only"][1]
            if n-i <= m:
                assert a["T"] == 0 and a["S"] == -increments[i]
            if clock == "pre" and m == 1:
                assert a["S"] == -efforts[i]
    if clock == "pre":
        assert x["pulses"][-1]["D"] == efforts[-1]


def test_time_identity_and_failure_retention():
    zero = [(0,0,0,0)]*3
    assert rb.pulse(zero,0,2,remaining=3)["D"] == 0
    with pytest.raises(ValueError,match="Incomplete"):
        rb.pulse(zero,0,2,remaining=4)
    with pytest.raises(ValueError,match="current field"):
        rb.pulse([(1,4,2,1)],0,1,remaining=1,clock="pre")
    with pytest.raises(ValueError,match="alignment"):
        rb.pulse([(1,5,3,1)],0,1,remaining=1)
    with pytest.raises(ValueError,match="identity"):
        rb.pulse([(1,4,-2,1)],0,1,remaining=1)
    for bad in (math.inf,-1,math.nan):
        with pytest.raises(ValueError):
            rb.pulse(zero,bad,2,remaining=3)
    # Each charge identity alone holds but the same state has two unequal charges.
    bad = [[(0,0,0,0),(0,1,0,1)],[(0,0,0,0)]]
    with pytest.raises(ValueError,match="Adjacent"):
        rb.ledger(bad,[0,0],1)
    diagnostic = rb.ledger(bad,[0,0],1,require_adjacent=False)
    assert diagnostic["closure"] == diagnostic["absolute"] == 1


def test_affine_support_is_attained_with_shared_coefficients():
    z = [1,-1]
    d = [F(1,2),F(-1,2)]
    maps = [[[1,3],[0,-1]], [[1,0],[1,F(1,2)]], [[2,1],[0,0]]]
    drive = [[-2,1],[0,1],[2,3]]
    uncertain = [[[0,1],[1,0],[1,-1],[0,-1]],
                 [[1,0],[0,-1],[0,-1],[1,0]],
                 [[0,0],[1,-1],[0,0],[1,1]]]
    ans = rb.affine_box(z,d,maps,drive,uncertain,F(1,4),c=F(1,2))
    observed = []
    # Direct state evolution, with no adjoint or propagated center coefficients.
    for choice in product((-1,1), repeat=len(uncertain)):
        moves = np.einsum("n,nij->ij",np.asarray(choice),np.asarray(uncertain))
        free = np.array(z,dtype=object)+moves[0]
        paid = free + np.array(d,dtype=object)
        value = -F(1,4)
        for a, b, error in zip(maps, drive, moves[1:], strict=True):
            operator = np.array(a,dtype=object)
            free = operator@free+b+error
            paid = operator@paid+b+error
            value += (paid@paid-free@free)/2
        observed.append(value)
    assert min(observed) == ans["low"] and max(observed) == ans["high"]
    assert sum(observed)/len(observed) == ans["mid"]
    assert ans["error_high"] == ans["error_low"] == 0


def test_always_promote_fixed_width_scalar_types_before_multiplication():
    # Fraction(np.int64) can propagate fixed-width multiplication overflow.
    value = np.int64(2**62)
    ans = rb.affine_box([value],[value],[[[1]]],[[0]],[],0)
    assert ans["mid"] == 3*2**124
    assert rb.rat(np.float32(.5)) == F(1,2)
    assert rb.policy_score(1,1,np.array([-.5]),np.array([1]),.25) == F(1,2)


def test_training_history_can_be_uninformative_after_gating():
    # x'=x+u, x0=1. Ungated applies -1, then 0. A learned gate rejects -1.
    assert rb.policy_score(F(1,4),2,[],[],0) == math.inf
    old_error = -F(7,4)-1
    assert max(old_error,0)==0
    gate = rb.policy_score(1+4+F(1,4),2,[-1],[1],0)
    assert gate == F(17,4)  # Reached x=1, took +1 instead of no action at x=0.


def test_signed_bounds_cover_unresolved_loading_and_nonlinear_errors():
    # Exhaustive independent signs on model defects, terminal and initial uncertainty.
    z = [F(1,2)]
    a = [[[-2]],[[F(1,3)]]]
    bias = [[F(1,2)],[F(3,4)]]
    rz, rd = F(1,16), F(1,32)
    interval = rb.affine_box(z,[F(-1,4)],a,bias,[[[1],[1],[-1]]],F(1,4),
                             zero_defects=[rz]*3,difference_defects=[rd]*3,saving_error=F(1,8))
    for e in product((-1,0,1), repeat=8):
        x = z[0]+e[0]+rz*e[1]
        y = x-F(1,4)+rd*e[2]
        total = -F(1,4)+F(e[7],8)
        for j,k in enumerate((1,-1)):
            external = bias[j][0]+k*e[0]+rz*e[2*j+3]
            x = a[j][0][0]*x+external
            y = a[j][0][0]*y+external+rd*e[2*j+4]
            total += y**2-x**2
        assert interval["low"] <= total <= interval["high"]
    assert rb.affine_box([0],[0],[],[],[],2)["low"] == -2
    with pytest.raises(ValueError,match="Negative error"):
        rb.affine_box([0],[0],[],[],[],2,zero_defects=[-1])


def test_expansion_can_certify_both_signs():
    examples = rb.run()
    assert examples["amplifying",1][1] == -F(5,4)
    assert examples["viscous",1][1] == -F(3,64)
    positive = rb.affine_box([1],[-F(1,2)],[[[2]],[[F(1,4)]]],[[-2],[-2]],
                            [[[0],[F(1,4)],[0]], [[0],[0],[F(1,4)]]], F(11,16))
    assert positive["low"] == F(23,32)
    eps = F(1,2**100)
    for x in (F(1,91),F(1,2**350),F(0),F(1,4),F(3400000000001,3)):
        y = rb.sqrt_upper(x)
        assert max(y-eps,0)**2 <= x <= y**2


def test_integrated_work_requires_the_rk_correction():
    # Conservative quadratic advection. The drive is picked to put the cost near zero.
    def adv(y):
        return (-y[0]*y[1], y[0]**2)
    def energy(y):
        return (y[0]**2+y[1]**2)/2

    z, x = (F(1), F(0)), (F(3,4), F(0))
    initial_gap = energy(x)-energy(z)
    direct = initial_gap+F(1,12800)
    via_work = direct+2*initial_gap
    correction = F(0)
    for remaining in (2,1):
        z, x, r = rb.rk4_pair(z, x, [F(-379,200), 0], [F(1,8), F(1,2)], F(1,2), adv)
        assert r["transport"] == 0
        direct += energy(x)-energy(z)
        via_work += remaining*(r["load"]+r["viscous"])
        correction += remaining*r["rk"]
    assert direct == via_work+correction
    assert F(-12,10000) < direct < F(-11,10000) < 0 < F(16,10000) < via_work < F(17,10000)
    # Do not silently enforce zero advection work on an incompatible map.
    _, _, r = rb.rk4_pair([0], [1], [0], [0], F(1,8), lambda y: y)
    assert r["transport"] > 0 and r["load"] == r["viscous"] == 0
    with pytest.raises(ValueError,match="Invalid RK"):
        rb.rk4_pair([0], [1], [0], [-1], 1, lambda y: y)


def test_projection_support_is_sharp_and_handles_absent_bands():
    assert rb.band_interval(5,5,4,1)==(5,13)
    assert rb.band_interval(1,4,-4,4)==(0,0)
    assert rb.band_interval(1,4,0,0)==(0,8)
    assert rb.band_interval(7,0,0,0)==(0,0)
    # At B=5, Q=5, A_low=4, Q_low=1, z_low=2 and d_low=1. Both
    # orientations of the remaining unit reference attain opposite endpoints.
    for k, s in enumerate((-1,1)):
        assert rb.band_interval(5,5,4,1)[k] == (2+1)**2+(1+2*s)**2-5
    for values in ((1,0,1,0),(1,1,3,1),(5,2,0,3)):
        with pytest.raises(ValueError):
            rb.band_interval(*values)


def test_paired_tree_hidden_bands_ties_alarms_and_invalidity():
    h, n = 4,3
    commands = np.zeros((h,n,8))
    commands[0,:,0] = -.25
    fee = .01*np.mean(commands**2,axis=-1)
    pair = np.zeros((h,h,n,7))
    # Three starts. At start 0 all field difference is low frequency.
    # At start 1 it is all high. Start 2 fails after an initially valid edge.
    for k in range(h):
        pair[k,0,:,:4] = [1,.5625,-.5,.0625]
        pair[k,0,0,4:6] = [-.5,.0625]
        pair[k,1:k+1,:,:2] = .5625
    pair[3,1,2,0] = math.nan
    flags = np.zeros((h,n),bool)
    alarm = flags.copy()
    alarm[1,1] = True
    record = dict(paired=pair,fee=fee,executed=commands,bad=flags,alarm=alarm)
    obs = rb.tree_diagnostics(record,windows=(1,4))
    assert len(obs)==12
    assert obs[0]["covered"]==1 and obs[0]["decided"]==0
    assert obs[1]["negative"]==1 and obs[1]["mean_width"] < obs[0]["mean_width"]
    assert obs[2]["eligible"]==0 and obs[2]["mean_width"] is None
    assert obs[5]["alarm"] and obs[5]["decided"]==0
    assert all(not a["valid"] and a["covered"] is None for a in obs[8:])
    pair[2,1,0,0:2] = .75
    with pytest.raises(ValueError,match="Adjacent"):
        rb.tree_diagnostics(record)
    pair[2,1,0,0:2] = .5625
    pair[2,1,0,2] = 1.
    with pytest.raises(ValueError,match="identity"):
        rb.tree_diagnostics(record)
    pair[2,1,0,2] = 0.
    fee[1,0]=1
    with pytest.raises(ValueError,match="price"):
        rb.tree_diagnostics(record)


def test_stratified_estimator_matches_sampling_without_replacement():
    pop = [[-2,1,2],[0,-4,5,6]]
    size = [2,2]
    combos = [list(combinations(range(len(x)), n)) for x,n in zip(pop,size,strict=True)]
    sample = []
    for indices in product(*combos):
        strata = [(len(x),{i:x[i] for i in idx}) for x,idx in zip(pop,indices,strict=True)]
        sample.append(rb.stratified_total(strata))
    target = sum(map(sum,pop))
    assert sum(x for x,_ in sample)/len(sample) == target
    assert sum((x-target)**2 for x,_ in sample) == sum(v for _,v in sample)
    assert rb.stratified_total([(2,{0:7})]) == (14,None)
    assert rb.stratified_total([(1,{0:7})]) == (7,0)
    with pytest.raises(ValueError):
        rb.stratified_total([(2,{1:math.nan})])


def test_selection_uses_complete_refits_and_can_abstain():
    # A marginal miss at 1/20 for a policy chosen only on a calibration event.
    values = []
    for row in range(1,21):
        a = rb.policy_score(1+F(row-19,20),1,[-F(19,20)],[1],F(19,20))
        b = rb.policy_score(1,1,[],[],0)
        values.append(rb.block_score([[a,b],[b,b]],starts=2,policies=2))
    assert values == [F(x,20) for x in range(1,21)]
    deploys = failures = 0
    for i, v in enumerate(values):
        q = rb.quantile(values[:i]+values[i+1:],F(1,20))
        if F(19,20) >= q:
            deploys += 1
            failures += v>F(19,20)
    assert failures == deploys == 1  # No conditional guarantee given acceptance.
    assert rb.quantile(values[:18],F(1,20)) == math.inf
    assert rb.policy_score(2,0,[0],[1],0) == math.inf
    assert rb.policy_score(0,0,[],[],0,valid=False) == math.inf
    assert rb.quantile(values[:18]+[math.inf],F(1,20))==math.inf
    with pytest.raises(ValueError,match="Incomplete"):
        rb.block_score([[0,0],[1]],starts=2,policies=2)
    with pytest.raises(ValueError,match="Gate"):
        rb.policy_score(1,1,[0],[1],1)


def _integrate(x, drift, viscosity, command, n):
    # The transverse velocity drops out for this invariant subspace. Integrate
    # the physical field independently of the two-dimensional closed form.
    k = np.fft.fftfreq(x.shape[-1])*x.shape[-1]
    multiplier = -viscosity*k*k-1j*drift*k
    def rhs(y):
        return np.fft.ifft(multiplier*np.fft.fft(y)).real+command
    h = 1/512
    for _ in range(n):
        first = rhs(x)
        second = rhs(x+h*first/2)
        third = rhs(x+h*second/2)
        fourth = rhs(x+h*third)
        x = x + h*(first+2*second+2*third+fourth)/6
    return x


@pytest.mark.parametrize("decay,phase",product((F(1,2),F(1,4)),(1,-1)))
def test_real_space_shear_clock_and_action_derivative(decay,phase):
    cases=rb.phase_grid()
    drift = math.pi if phase==-1 else 0
    nu = -math.log(float(decay))
    nu0 = math.log(2)
    basis = 2*np.cos(2*math.pi*np.arange(16)/16)
    directions = np.array(list(product((-1,1),repeat=2)))
    h = 1.e-3
    actions = np.array([0.,-.25,-.25-h,-.25+h])
    def cost(y):
        return np.mean(y*y,axis=-1)/2
    initial = np.broadcast_to(basis,(len(directions),len(actions),16))
    y = _integrate(initial,0.,nu0,2*nu0*actions[None,:,None]*basis,512)
    value = cost(y) + actions[None,:]**2/800
    np.testing.assert_allclose(value[0],(.5+actions)**2+actions**2/800,atol=1e-12,rtol=0)
    density = (.875*nu0)/(1-math.exp(-nu0/4))
    for j in range(2):
        y = _integrate(y,drift,nu,0.,384)
        y = _integrate(y,drift,nu,density*directions[:,j,None,None]*basis,128)
        value += cost(y)
        if j == 0:
            assert (value[:,1]<value[:,0]).all()
    kappa = nu-1j*drift
    g = density*((1-np.exp(-kappa/4))/kappa).real
    assert .7*.875 < g <= .875+1e-14
    q = phase * float(decay)
    signed = ((q+q**3)*directions[:,0]+q*q*directions[:,1])*g
    def predicted(u):
        return u*u/800+(u+u*u)*(1+q*q+q**4)+2*u*signed
    excess = value[:,1]-value[:,0]
    np.testing.assert_allclose(excess,predicted(-.25),rtol=0,atol=1e-9)
    gradient = -.25/400+.5*(1+q*q+q**4)+2*signed
    np.testing.assert_allclose((value[:,3]-value[:,2])/(2*h),gradient,atol=1e-8,rtol=0)
    np.testing.assert_allclose((value[:,3]+value[:,2]-2*value[:,1])/(h*h),
                               1/400+2*(1+q*q+q**4),atol=1e-6,rtol=0)
    for name,selection in (("independent",np.arange(4)),("persistent",np.array([0,3]))):
        case=cases[decay,phase,name]
        losses=excess[selection]
        assert F(int((losses>0).sum()),len(losses))==case["probability"]
        assert float(case["low"])-1e-9<=min(losses)<=max(losses)<=float(case["high"])+1e-9
        assert (case["high"]<0)==(case["probability"]==0)
