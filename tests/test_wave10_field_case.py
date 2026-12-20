"""Small algebraic and dynamic tests with no selected empirical trajectories."""
import numpy as np
import pytest
import torch

from paper.wave10.review import field_trial as f


def random_bank():
    rng=np.random.default_rng(3)
    def field(n):
        spec=np.fft.rfft2(rng.normal(size=(n,64,64)),norm="forward")
        spec[:,0,0]=0.
        return np.concatenate((spec[:,:22,:22],spec[:,-21:,:22]),1)
    return dict(initial=field(2),jets=field(8),drive=rng.normal(size=(2,6,4)),
                original_readout=rng.normal(size=(4096,8)).astype(np.float32)*.01)


def test_phases_and_padding():
    rng=np.random.default_rng(712)
    y,x=np.mgrid[0:128,0:128]*(2*np.pi/128)
    for a,b in rng.normal(size=(3,2)):
        modes=f.drive(np.array([np.cos(a),np.sin(a),np.cos(b),np.sin(b)]))
        physical=np.fft.irfft2(f.pad(modes,128),norm="forward")
        np.testing.assert_allclose(physical,-4*np.cos(4*y+a)-2*np.cos(4*x+b),atol=3.e-14)
    with pytest.raises(ValueError):
        f.frequencies(64,22)


@pytest.mark.parametrize("n,k",[(64,21),(128,42),(192,63),(256,84)])
def test_conservative_flux_gradient_and_parseval(n,k):
    x=f.pad(random_bank()["initial"],n)
    cpu,gpu=f.Gradient(n,k),f.Flux(n,k,device="cpu")
    rhs=cpu.slope(x,0)
    flux=gpu.slope(torch.from_numpy(x),0).numpy()
    np.testing.assert_allclose(rhs,flux,atol=3.e-15)
    w=cpu.values(x)
    z=cpu.values(rhs+cpu.damp*x)
    np.testing.assert_allclose((w*z).mean((-2,-1)),0.,atol=2.e-14)
    np.testing.assert_allclose(cpu.energy(x),gpu.energy(torch.from_numpy(x)).numpy(),rtol=1.e-12)


def test_shear_flow_known_decay():
    # One y mode with zero drive has no advection.
    w=np.zeros((1,64,33),complex)
    w[:,[7,-7],0]=1.3
    for engine in (f.Gradient(64,21),f.Flux(64,21,"cpu")):
        x=engine.array(w)
        y=engine.advance(x,0.,40)
        np.testing.assert_allclose(engine.host(y),np.exp(-.0049)*w,atol=1.e-13,rtol=1.e-13)


def test_strict_rule_and_terminal_truncation():
    terms=np.array([[[1.,1.],[.95,.9],[.9,1.1],[.96,.9],[.65,1.001]]])
    fee=np.array([[0.,0.,.001,.001,.002]])
    d=np.zeros_like(fee)
    keep=np.ones(1,bool)
    assert f.choose(terms,d,fee,keep)[0]==1
    assert f.choose(terms[:,:,:1],d,fee,keep)[0]==4
    d[0,4]=.349
    assert f.choose(terms[:,:,:1],d,fee,keep)[0]==2
    terms[0,3]=terms[0,1]
    assert f.choose(terms,d,fee,keep)[0]==1
    terms[0,2,1]=np.nan
    assert f.choose(terms,d,fee,keep)[0]==0


def test_two_implementations_on_short_history():
    bank=random_bank()
    a,b=[f.simulate(bank,engine,2,[0,1],6) for engine in
         (f.Gradient(64,21),f.Flux(64,21,"cpu"))]
    for name,x in a.items():
        np.testing.assert_allclose(x,b[name],atol=3.e-12)
    assert (a["field"][:,-1,:,1:]==0.).all()
    assert np.any(a["choice"]!=0)
    assert np.allclose(a["zero"][:,0],a["field"][:,0,0,0])

def test_roster_and_frozen_plan(tmp_path):
    from scripts import run_wave10_field_case as run
    jobs=list(run.jobs())
    assert len({j["experiment_id"] for j in jobs})==10
    assert sum(len(j["starts"]) for j in jobs)==130
    assert [j["grid_id"] for j in jobs if j["device"]=="cpu"]==[0,2]
    assert all(j["preview"]==4 and j["periods"]==500 for j in jobs)
    assert run.assigned_environment(2)["HIP_VISIBLE_DEVICES"]=="2"
    assert run.assigned_environment(None)["CUDA_VISIBLE_DEVICES"]==""
    row=run.identity()
    assert all(len(k)==64 for k in row.values())
    run.save(tmp_path/"plan.json",dict(source=row,jobs=jobs))
    assert run.read(tmp_path/"plan.json")["jobs"]==jobs
    with pytest.raises(ValueError):
        f.simulate(random_bank(),f.Gradient(64,21),2,[1,1],6)
