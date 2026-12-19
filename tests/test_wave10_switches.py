"""Check all 256 sign patterns, non-monotone minima and exact amplitude changes."""
import numpy as np
import pytest

from scripts import summarize_wave10_switches as s


def test_all_truth_tables():
    n = 256
    q = np.zeros((n, 20, 3))
    q[..., 0] = 3.
    up = (np.arange(n)[:,None] & 2**np.arange(8)) > 0
    q[..., 1] = np.where(np.tile(up, (1, 3))[:, :20], 4., 2.)
    q[..., 2] = q[..., 1]
    group = dict(costs=q, ok=np.ones(n, bool))
    for name in ("free", "paid"):
        flags, hist = s.truth(group, name, np.ones(n, bool))
        assert (hist == 1).all() and flags["complete"].all()
        assert flags["always"].sum() == flags["never"].sum() == 1
        assert flags["multi"].sum() == n-8
        for t, bit in (("A", 240), ("F", 170), ("V", 204)):
            assert np.where(flags[t+"_determines"])[0].tolist() == [bit]
            assert np.where(flags[t+"_opposite"])[0].tolist() == [255-bit]
            assert flags[t+"_matters"].sum() == 240
            assert flags[t+"_mixed"].sum() == 110
    group["ok"][3] = False
    q[2,0,1] = q[2,0,2] = 3.
    q[4,8,1] = q[4,8,2] = 5.
    selected = np.arange(256) > 0
    masks, freq = s.truth(group, "free", selected)
    assert freq.sum() == 252
    assert np.where(masks["missing"])[0].tolist() == [3]
    assert np.where(masks["ambiguous"])[0].tolist() == [2, 4]


def test_zeroes_of_lower_envelope():
    # A veto-free minimum can cross twice, in opposite directions.
    left = np.array([[-1., -3.], [2., -2.], [1., 2.], [-1., 3.], [-1., 1.], [0., 1.]])
    right = np.array([[3., 1.], [1., 2.], [2., 1.], [3., -1.], [4., .3], [1., 1.]])
    n=len(left)
    q = np.full((n, 20, 3), 10.)
    q[:, 16, 1:] += left
    q[:, 17, 1:] += right
    data = dict(costs=q,ok=np.ones(n,bool))
    mask, detail = s.drive(data,"paid",np.ones(n,bool),False)
    assert mask["upward"].tolist() == [True, True, False, False, True, False]
    assert mask["ambiguous"].sum() == 1 and mask["interior_only"][3]
    assert detail["median"] == .5 and detail["max_band"] < 2.e-8
    assert mask["positive_2"][3] and mask["negative_1"][0]
    free, _ = s.drive(data,"free",np.ones(n,bool),False)
    assert free["interior_only"].sum() == 0 and free["upward"][3]
    q[0,17] = np.nan
    assert s.drive(data,"free",np.ones(n,bool),False)[0]["unavailable"].sum()==1


@pytest.mark.parametrize("viscous", (False, True))
def test_held_drive_in_modal_space(viscous):
    rng = np.random.default_rng(219)
    n = 4096
    z, x, u, f = rng.normal(size=(4,n,6))
    d = np.exp(-.2*np.arange(1.,7.)) if viscous else np.ones(6)
    w = (1-d)/(.2*np.arange(1.,7.)) if viscous else np.ones(6)
    def charges(t):
        def field(a):
            return .5*(a**2).sum(-1)
        return np.stack((field(z*d+t*f*w),field(x*d+t*f*w),
                         field(x*d+(u+t*f)*w)+.02*field(u)), axis=-1)
    a,b = charges(0), charges(1)
    q = np.zeros((n,20,3))
    j = 18 if viscous else 16
    q[:,j] = a
    q[:,j+1] = b
    group = dict(costs=q,ok=np.ones(n,bool))
    chosen = np.ones(n, bool)
    for name in ("free", "paid"):
        flags, stats = s.drive(group,name,chosen,viscous)
        assert flags["upward"].sum()>50 and stats["max_band"] < 1.e-5
        for i in range(1,4):
            t = i/4
            actual = charges(t)
            u0, free, pulse = actual.T
            delta = np.where(s.cr.gate(actual),pulse,free)-u0 if name=="paid" else free-u0
            assert (delta[flags[f"positive_{i}"]] > 0).all()
            assert (delta[flags[f"negative_{i}"]] < 0).all()
            interpolated = (1-t)*a+t*b
            np.testing.assert_allclose(interpolated[:,1:]-interpolated[:,:1],
                                       actual[:,1:]-actual[:,:1], atol=8.e-14)


def test_no_extrapolation_past_the_right_endpoint():
    with pytest.raises(ValueError):
        s.threshold(np.ones((4,2)), -np.ones((4,2)), np.zeros(4))


def test_archived_example_and_sign_table():
    from scripts.wave10_drive_curves import witness
    from scripts.wave10_report_followups import drive_signs
    folder = s.ROOT/"results/wave10_archive/crossing"
    gap, scale, zeros, peak = witness(folder)
    assert zeros == pytest.approx((.23175008, .47243267), abs=1.e-8)
    assert peak == pytest.approx(.33746212, abs=1.e-8)
    for t in (.232,.472):
        assert ((1-t)*gap[0]+t*gap[1]).min()>scale
    text=drive_signs(folder.parent)
    for k in ("1166", "56.93", "0.5457", "1,247"):
        assert k in text
