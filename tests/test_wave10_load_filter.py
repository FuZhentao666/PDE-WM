"""Independent CPU checks for the delayed load predictor. All fields are synthetic."""
from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from pde_wm.wave10 import common, design, teaching, harmonics, panel, load_filter as lf
    from pde_wm.wave10.bank import energy, effort
    from pde_wm.wave10.forcing import coefficients, load_map
    from pde_wm.wave10.observer import Causal

L = 6


def load_uncertainty(horizon):
    """Renewal recursion for the synthetic multi_jump law in the theory note.

    All errors are divided by the risk of the zero forecast. This computation
    never runs in training or in the deployed predictor.
    """
    mu = 1.05
    second = (.8**2 + .8*1.3 + 1.3**2)/3.
    chi = -math.sin(.4*math.pi)/(.4*math.pi)
    start = [0.]*horizon
    start[0] = 1.
    risk = second
    for j in range(horizon):
        low = 7 if j == 0 else 9
        for age in range(low, low+6):
            if j+age >= horizon:
                break
            hazard = 1./(low+6-age)
            prob = start[j]*(low+6-age)/6.
            start[j+age] += prob*hazard
            if_jump = second - mu**2*chi**2
            mixture = second - 2*mu**2*chi + mu**2*chi**2
            risk += prob*hazard*(if_jump + (1.-hazard)*mixture)
    changes = sum(start)-1.
    persist = second + 2*(second-mu**2*chi)*changes
    return changes, risk/(horizon*second), persist/(horizon*second)


def setup_grid(env):
    m = 16 if env == "turb" else 36
    meta = dict(spatial_shape=(64,64), spatial_dim=2, env=common.ENVS[env],
                num_sensors=m, noise_std=.03 if env == "turb" else .02)
    pde = common.environment(meta)
    coords = teaching.layout(meta)
    response, axes, _ = lf.sensor_geometry(pde, coords)
    return meta, pde, coords, response, axes


def additive(batch=28, frames=15, seed=987):
    """Exactly additive forcing and executed controls at the default Turb sites."""
    _, pde, coords, response, axes = setup_grid("turb")
    rng = torch.Generator().manual_seed(seed)
    actions = torch.rand(batch, frames-1, 8, generator=rng, dtype=torch.double)-.5
    phi = 2.*torch.pi*torch.rand(batch, 2, generator=rng, dtype=torch.double)
    fp = torch.cat((phi, torch.ones(batch, 1, dtype=torch.double)), dim=1)
    y, x = (coords.double()*2*torch.pi/64).T
    force = -4.*((4.*y+phi[:,0:1]).cos() + .5*(4.*x+phi[:,1:2]).cos())
    increments = force[:,None,:]*(pde.dt*pde.substeps) + actions @ response
    start = torch.randn(batch, 1, len(coords), generator=rng, dtype=torch.double)
    sensor = start+torch.cat((torch.zeros_like(start), increments.cumsum(1)), dim=1)
    target = (coefficients(fp) @ load_map(pde).double())[:,None].expand(-1,frames,-1).clone()
    target[:,-1] = 0.
    valid = torch.ones(batch,frames,dtype=torch.bool)
    valid[:,-1] = False
    return dict(clean=sensor, work=target, action=actions, valid=valid), response, axes


def sequence(net, data, mask=None):
    y = data["clean"].float()
    controls = data["action"].float()
    previous = torch.cat((torch.zeros_like(controls[:, :1]), controls), 1)
    mask = torch.ones_like(y) if mask is None else mask
    return net(y, None, mask, None, previous)[1]


@unittest.skipUnless(torch is not None, "requires torch")
class LoadFilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.data, cls.response, cls.axes = additive()
        cls.net, cls.metrics = lf.fit(cls.data, cls.response, cls.axes, .03)

    def test_geometry_matches_physical_actuators_and_two_visible_load_axes(self):
        for env in ("jets","turb"):
            _, pde, coords, response, axes = setup_grid(env)
            y, x = coords.T
            physical = pde.ctrl_curls[:,y,x]*(pde.dt*pde.substeps)
            torch.testing.assert_close(response, physical.double())
            mapping = load_map(pde).double()
            self.assertEqual(int(torch.linalg.matrix_rank(mapping, rtol=1.e-5)), 2)
            torch.testing.assert_close(axes @ axes.T, torch.eye(2, dtype=axes.dtype))
            self.assertLess(float((mapping-mapping @ axes.T @ axes).norm()/mapping.norm()), 1.e-5)
            self.assertRaises(ValueError, lf.sensor_geometry, pde, coords[:1].repeat(2,1))

    def test_registration_and_no_random_fit(self):
        self.assertEqual((lf.TAPS, lf.RANK, lf.RIDGE), (6,2,1.e-3))
        self.assertEqual(self.metrics["rows"], 28*(15-1-L))
        self.assertEqual(self.metrics["coefficients"], 16*L*2)
        self.assertGreater(self.metrics["zero_train_mse"], self.metrics["expected_train_mse"])
        self.assertLess(self.metrics["normal_equation_residual"], 1.e-12)
        self.assertEqual(sum(p.numel() for p in self.net.parameters()), 0)
        before = torch.random.get_rng_state()
        other, _ = lf.fit(self.data, self.response, self.axes, .03, block=3)
        torch.testing.assert_close(before, torch.random.get_rng_state())
        for a,b in zip(self.net.buffers(), other.buffers()):
            torch.testing.assert_close(a,b)

    def test_direct_normal_equations_and_target_time_alignment(self):
        # Deliberately change the target at every time index. A shifted target
        # cannot agree with the independently accumulated cross-moments.
        data, response, axes = additive(batch=5, frames=19)
        rng = torch.Generator().manual_seed(12781)
        data["work"] = torch.randn(5,19,8,generator=rng,dtype=torch.double) @ axes.T @ axes
        data["clean"] += .2*torch.randn(5,19,16,generator=rng,dtype=torch.double)
        data["valid"][0,12:] = False
        sigma = .03
        net, metrics = lf.fit(data,response,axes,sigma)
        design_rows, targets = [], []
        for i in range(5):
            for k in range(L,19):
                if not data["valid"][i,k]:
                    continue
                delta = (data["clean"][i,k-L+1:k+1] - data["clean"][i,k-L:k]
                         - data["action"][i,k-L:k] @ response)
                design_rows.append(delta.T.contiguous().view(-1))
                targets.append(data["work"][i,k])
        x, y = torch.stack(design_rows), torch.stack(targets)
        tri = 2*torch.eye(L,dtype=x.dtype)-torch.diag(torch.ones(L-1,dtype=x.dtype),1)
        tri -= torch.diag(torch.ones(L-1,dtype=x.dtype),-1)
        noise = torch.block_diag(*([tri]*16))*sigma**2
        gram = x.T @ x/len(x)+noise
        system = gram + 1.e-3*gram.diag().mean()*torch.eye(len(gram),dtype=x.dtype)
        weight = torch.linalg.solve(system, x.T @ y/len(x))
        torch.testing.assert_close(net.weight.double() @ axes, weight, atol=1.e-6, rtol=1.e-6)
        mse = ((x @ weight-y).square().mean()+(weight.T @ noise @ weight).trace()/8.)
        self.assertAlmostEqual(float(mse),metrics["expected_train_mse"],places=11)

    def test_unavailable_frames_never_influence_teacher_moments(self):
        data, g, axes = additive(batch=8)
        data["valid"][0,10:] = False
        baseline, _ = lf.fit(data,g,axes,.03)
        for name in ("clean", "work"):
            data[name][~data["valid"]] = torch.nan
        # The action taking the state into the unavailable terminal frame
        # cannot be used to predict the load at its own decision time.
        data["action"][~data["valid"][:,1:]] = torch.nan
        safe, _ = lf.fit(data,g,axes,.03)
        torch.testing.assert_close(baseline.weight,safe.weight)
        data["valid"][0,12] = True
        self.assertRaises(ValueError, lf.fit, data,g,axes,.03)
        data["valid"][0,12] = False
        data["work"][2,11] = torch.nan
        self.assertRaises(FloatingPointError, lf.fit, data,g,axes,.03)
        data["valid"][:,-1] = True
        self.assertRaises(ValueError, lf.fit, data,g,axes,.03)

    def test_segment_projection_preserves_exact_gaps(self):
        mask = torch.tensor([[[0,1,0,0,1,0,1], [1,1,0,0,0,0,0],
                              [0,0,1,0,0,0,0]]], dtype=torch.double).transpose(1,2)
        p = lf._bridge(mask)
        torch.testing.assert_close(p,p.transpose(-1,-2))
        torch.testing.assert_close(p,p @ p)
        delta = torch.arange(1.,7.,dtype=torch.double)
        expected = torch.tensor([[[0.,3.,3.,3.,5.5,5.5],[1.,0.,0.,0.,0.,0.],
                                  [0.,0.,0.,0.,0.,0.]]],dtype=torch.double)
        torch.testing.assert_close(p @ delta, expected)

    def test_polynomial_completion_preserves_data_and_meets_error_bound(self):
        rng = torch.Generator().manual_seed(9101)
        for width in (2,4):
            d = L*width
            u = torch.randn(d,d,generator=rng,dtype=torch.double)
            cov = u.T @ u + 4.*torch.eye(d,dtype=u.dtype)
            relax,beta,_,bound = lf._iteration(cov,torch.linalg.cholesky(cov))
            masks = (torch.rand(12,L+1,width,generator=rng)>.38).double()
            masks[0] = 0.
            masks[1] = 1.
            projectors = lf._bridge(masks)
            x = torch.randn(12,d,generator=rng,dtype=torch.double)
            got = lf._complete(x,projectors,relax,beta)
            torch.testing.assert_close(got[0], torch.zeros_like(x[0]))
            torch.testing.assert_close(got[1], x[1])
            for i in range(len(x)):
                p = torch.block_diag(*projectors[i])
                obs = p @ x[i]
                optimum = cov @ p @ torch.linalg.pinv(p @ cov @ p, hermitian=True) @ obs
                torch.testing.assert_close(p @ got[i], obs)
                self.assertLessEqual(float((got[i]-optimum).norm()),
                                     bound*float((obs-optimum).norm())+1.e-11)


    def test_sequence_chunking_single_step_and_blind_reset(self):
        data, _, _ = additive(batch=5,frames=21,seed=3209)
        y = data["clean"].float()
        previous = torch.cat((torch.zeros(5,1,8),data["action"].float()),1)
        previous[:,0] = torch.nan  # unused at the start
        rng = torch.Generator().manual_seed(9341)
        mask = (torch.rand(y.shape,generator=rng)>.35).float()
        expect = sequence(self.net,data,mask)
        y[mask==0] = torch.nan
        causal, reset = Causal(self.net), Causal(self.net,reset=True)
        got, other, chunk = [], [], []
        for k in range(y.shape[1]):
            got.append(causal.update(k,y[:,k],mask[:,k],previous[:,k])[1])
            other.append(reset.update(k,y[:,k],mask[:,k],previous[:,k])[1])
        state = None
        for start,stop in [(0,3),(3,14),(14,21)]:
            _,p,state = self.net(y[:,start:stop],None,mask[:,start:stop],None,previous[:,start:stop],state)
            chunk.append(p)
        torch.testing.assert_close(expect,torch.stack(got,1),rtol=3.e-5,atol=2.e-6)
        torch.testing.assert_close(expect,torch.cat(chunk,1),rtol=3.e-5,atol=2.e-6)
        torch.testing.assert_close(state,causal.memory)
        self.assertEqual(tuple(state.shape),(1,5,L*16*3))
        self.assertEqual(float(expect[:,0].abs().max()),0.)
        self.assertEqual(float(torch.stack(other).abs().max()),0.)

    def test_strict_latency_and_blackout(self):
        data, _, _ = additive(batch=6,frames=20)
        changed = {key:v.clone() for key,v in data.items()}
        cut = 8
        changed["action"][:,cut:] += .2
        changed["clean"][:,cut+1:] *= -3.
        original, alternate = sequence(self.net,data), sequence(self.net,changed)
        torch.testing.assert_close(original[:,:cut+1], alternate[:,:cut+1])
        self.assertGreater(float((original[:,cut+1]-alternate[:,cut+1]).abs().max()),1.e-4)
        mask = torch.ones_like(data["clean"],dtype=torch.float32)
        mask[:,cut:cut+8] = 0.
        blind = sequence(self.net,data,mask)
        self.assertGreater(float(blind[:,cut].abs().max()),.01)
        # Once fewer than two visible frames remain, there is no evidence.
        self.assertEqual(float(blind[:,cut+L-1:cut+9].abs().max()),0.)
        self.assertGreater(float(blind[:,cut+9].abs().max()),.01)

    def test_compensating_known_controls_and_constant_offsets(self):
        data, g, _ = additive(batch=5,frames=18)
        altered = {key:v.clone() for key,v in data.items()}
        rng = torch.Generator().manual_seed(6713)
        actions = .1*torch.randn(5,17,8,generator=rng,dtype=g.dtype)
        altered["action"] += actions
        altered["clean"] += torch.randn(5,1,16,generator=rng,dtype=g.dtype)
        altered["clean"][:,1:] += (actions @ g).cumsum(1)
        mask = (torch.rand(5,18,16,generator=rng)>.4).float()
        # Even through gaps, the offset cancels and the input response is removed.
        torch.testing.assert_close(sequence(self.net,data,mask),sequence(self.net,altered,mask),
                                   atol=2.e-6,rtol=2.e-5)

    def test_additive_forcing_recovery_and_orthogonal_rejection(self):
        data, _, _ = additive(batch=10,frames=14,seed=62179)
        pred = sequence(self.net,data)[:,L:-1].double()
        target = data["work"][:,L:-1]
        self.assertLess(float((pred-target).norm()/target.norm()), .01)
        torch.testing.assert_close(pred @ self.axes.T @ self.axes,pred,atol=1.e-7,rtol=1.e-6)

    def test_true_pde_step_is_seen_only_on_the_next_observation(self):
        meta,pde,coords,_,_ = setup_grid("turb")
        x = torch.zeros(2,1,64,64)
        a = torch.zeros(2,8)
        forcing = torch.tensor([[0.,0.,1.],[torch.pi,torch.pi,1.]])
        def observe(field):
            return pde.observe_sparse(field, meta["num_sensors"], noise_std=0., sensor_coords=coords)
        obs = Causal(self.net)
        y,m = observe(x)
        p0 = obs.update(0,y,m,a)[1]
        w = pde.step(x,a,forcing_params=forcing)
        y,m = observe(w)
        p1 = obs.update(1,y,m,a)[1]
        truth = coefficients(forcing) @ load_map(pde)
        self.assertEqual(float(p0.abs().max()),0.)
        self.assertTrue(bool(((truth*p1).sum(1)>0).all()))
        torch.testing.assert_close(p1[0],-p1[1],atol=1.e-6,rtol=1.e-5)

    def test_live_panel_cannot_see_a_current_phase_innovation(self):
        # Two synthetic trajectories have equal initial states and histories.
        # A different f_1 changes the privileged error metric at decision 1,
        # but the action must remain identical until observation 2.
        meta,pde,_,_,_ = setup_grid("turb")
        fp = torch.zeros(2,4,3)
        fp[:,:,2] = 1.
        fp[1,1:] = torch.tensor([torch.pi,torch.pi,1.3])
        observed = torch.ones(2,4,16)
        field = torch.zeros(2,1,64,64)
        baseline = []
        for k in range(4):
            field = pde.step(field,torch.zeros(2,8),forcing_params=fp[:,k])
            baseline.append(energy(field))
        bank = dict(meta=meta, initial=torch.zeros_like(field), forcing=fp, mask=observed,
                    noise=torch.zeros_like(observed), param=None, offset=0, eval_seed=0,
                    pair_id="synthetic", input_id="synthetic", zero=torch.stack(baseline,1),
                    dt=pde.dt, substeps=pde.substeps, period=pde.dt*pde.substeps,horizon=4)
        with TemporaryDirectory() as temp, patch.object(common,"ROOT",Path(temp)), \
                patch.object(panel,"case",return_value=bank), redirect_stdout(StringIO()):
            anchor = {"pod_basis": torch.eye(4096,3)}
            aid = common.ident(common.hashes(anchor))
            common.atomic(common.base("turb",42)/"anchor.pt",dict(anchor=anchor,id=aid))
            args = ("turb",42,42,"load_filter","forcing","default")
            status = lf._protocol("turb",42,"forcing","default")
            state = self.net.state_dict()
            status.update(state_id=common.ident(common.hashes(state)),anchor_id=aid)
            common.atomic(lf.observer_path(*args),dict(summary=status,model=state,sizes=(16,8)))
            arms = [["load_filter","forcing",scale,"forcing_span"] for scale in (.25,.5)]
            panel.run(Path(temp),env="turb",ds=42,seed=42,schedule="synthetic",n=2,
                      horizon=4,arms=arms,device="cpu")
            trace = common.load(Path(temp)/"panel.pt")["trace"]
            for lo in (2,4):
                a,b = trace["action"][lo:lo+2].clone()
                err = trace["control_error"][lo:lo+2].clone()
                self.assertEqual(float(a[0].abs().max()),0.)
                torch.testing.assert_close(a[:2],b[:2])
                self.assertGreater(float((a[2]-b[2]).norm()),1.e-4)
                self.assertGreater(float((err[0,1]-err[1,1]).abs()),1.e-3)
            del trace

    def test_sine_orbit_blindness_reverses_second_physical_action(self):
        # Two persistent phase loads, a prescribed zero first action, then
        # a choice between three actions on the actual second transition.
        for env, lower in (("turb",.0304),("jets",.0074)):
            meta,pde,_,_,_ = setup_grid(env)
            loc = design.positions(meta,"sine_grid",env,42)
            fp = torch.tensor([[0.,0.,1.],[torch.pi,torch.pi,1.]])
            x = pde.step(torch.zeros(2,1,64,64),torch.zeros(2,8),forcing_params=fp)
            y = pde.observe_sparse(x,len(loc),noise_std=0.,sensor_coords=loc)[0]
            # Finite solver precision leaves a small residual. Control the
            # possible benefit of resolving it with the nominal Gaussian noise.
            tv = float((y[0]-y[1]).norm()/(meta["noise_std"]*math.sqrt(2*math.pi)))
            self.assertLess(tv,1.e-3)
            choices = torch.zeros(3,8)
            choices[:,0] = torch.tensor([.25,-.25,0.])
            action = choices.repeat(2,1)
            final = pde.step(x.repeat_interleave(3,dim=0),action,forcing_params=fp.repeat_interleave(3,dim=0))
            costs = (energy(final)+effort(action)).reshape(2,3)
            self.assertEqual(costs.argmin(1).tolist(), [0,1])
            regret = costs-costs.amin(1,keepdim=True)
            self.assertEqual(int(regret.mean(0).argmin()),2)
            self.assertGreater(float(regret.mean(0).min())*(1.-tv), lower)

    def test_harmonic_layouts_change_only_the_registered_sensor_map(self):
        for env in ("jets","turb"):
            meta,pde,_,_,_ = setup_grid(env)
            for name in harmonics.NAMES:
                pts = design.positions(meta,name,env,42)
                g, axes, _ = lf.sensor_geometry(pde,pts)
                self.assertEqual(tuple(g.shape),(8,meta["num_sensors"]))
                self.assertEqual(len(pts.unique(dim=0)),meta["num_sensors"])
                spec = lf._protocol(env,42,"forcing",name)
                spec.pop("sensors")
                reference = lf._protocol(env,42,"forcing","default")
                reference.pop("sensors")
                self.assertEqual(spec, reference)
                torch.testing.assert_close(g.double(),
                                           (pde.ctrl_curls[:,pts[:,0],pts[:,1]]*(pde.dt*pde.substeps)).double())
                torch.testing.assert_close(axes,setup_grid(env)[4])

    def test_unpredictable_innovations_against_synthetic_phase_generator(self):
        # Draw no fields or benchmark data. A *diagnostic* privileged predictor
        # gets the exact prior load and last change time but never the next draw.
        _, pde, _, _, _ = setup_grid("turb")
        horizon = 500
        changes, risk, delayed = load_uncertainty(horizon)
        self.assertAlmostEqual(changes,43.11972274753704)
        self.assertAlmostEqual(risk,.19549743492470334)
        self.assertAlmostEqual(delayed,.302594594162979)
        self.assertAlmostEqual(load_uncertainty(7)[1],1./7.)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(67289)
            fp, _ = pde.sample_forcing_schedule(512,horizon,torch.device("cpu"),mode="multi_jump")
        actual = coefficients(fp.double()) @ load_map(pde).double()
        changed = (fp[:,1:] != fp[:,:-1]).any(-1)
        time = torch.arange(horizon)[None,:]
        last = torch.cat((torch.zeros_like(changed[:,:1]),changed),1)
        origin = torch.where(last,time,0).cummax(1).values[:,:-1]
        age = time[:,1:]-origin
        low = torch.where(origin==0,7,9)
        self.assertTrue(bool((age<=low+5).all()))
        h = torch.where(age>=low,1./(low+6-age).double(),0.)
        chi = -math.sin(.4*math.pi)/(.4*math.pi)
        factor = ((1.-h) + h*1.05*chi/fp[:,:-1,2].double())
        forecast = torch.zeros_like(actual)
        forecast[:,1:] = actual[:,:-1]*factor.unsqueeze(-1)
        copy = torch.zeros_like(actual)
        copy[:,1:] = actual[:,:-1]
        for expected, prediction in ((risk, forecast),(delayed,copy)):
            empirical = (actual-prediction).square().sum()/actual.square().sum()
            self.assertAlmostEqual(float(empirical),expected,delta=.012)
        for env, expected in (("turb",.00337299984),("jets",.00322715914)):
            mapping = load_map(setup_grid(env)[1]).double()
            floor = risk*float(mapping.square().sum())*(.8**2+.8*1.3+1.3**2)/(6*8)
            self.assertAlmostEqual(floor,expected,delta=2.e-7)


    def test_labels_checkpoint_and_deployment_with_synthetic_teacher(self):
        # Real teacher streams and hashes on a tiny temporary synthetic dataset.
        # No other splits exist here. A coordinate fixture stands in for the
        # learned task grid. All sensor streams are produced by the real solver.
        with TemporaryDirectory() as temp, patch.object(common,"ROOT",Path(temp)/"jobs"), \
                patch.object(common,"DATA",Path(temp)/"data"):
            env, ds = "jets", 42
            meta, pde, _, _, _ = setup_grid(env)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(78231)
                initial = pde.sample_initial_state(3,torch.device("cpu"))
            train = {"u":initial[:,None]}
            common.atomic(common.dataset(env,ds),dict(meta=meta,train_100=train))
            anchor = {"pod_basis":torch.eye(4096,3)}
            aid = common.ident(common.hashes(anchor))
            pack = dict(anchor=anchor,id=aid,info=dict(meta=meta,train=common.hashes(train)))
            common.atomic(common.base(env,ds)/"anchor.pt",pack)
            coords = {name:teaching.layout(meta,"shifted") for name in design.NAMES}
            cid = common.ident(common.hashes(coords))
            grid = dict(coordinates=coords,meta=dict(coord_id=cid,env=env,ds=ds,source_env=meta["env"]))
            common.atomic(design.path(env,ds),grid)
            for shard in range(8):
                with redirect_stdout(StringIO()):
                    args = dict(env=env,ds=ds,shard=shard,n=3,horizon=11,device="cpu")
                    teaching.run(None,**args)
                    teaching.run(None,**args,collect_grid=True)
                    teaching.run(None,**args,collect_harmonics=True)
            ids = []
            for name in ("default","task_grid",*harmonics.NAMES):
                kwargs = dict(env=env,ds=ds,sensors=name)
                summary = lf.train(None,**kwargs)
                self.assertEqual(summary,lf.train(None,**kwargs))
                self.assertEqual(summary["seed"],42)
                self.assertEqual(summary["rows"],8*3*(11-L))
                self.assertEqual(summary["horizon"],11)
                self.assertEqual(summary["anchor_id"],aid)
                ids.append(summary["sensor_id"])
                data = lf.labels(env,ds,"forcing",name)[0]
                y = data["clean"][:3,:2].clone()
                del data
                with patch.object(lf,"labels",side_effect=AssertionError("Training lookup")), \
                        patch.object(lf,"environment",side_effect=AssertionError("PDE lookup")), \
                        patch.object(lf,"positions",side_effect=AssertionError("Grid lookup")):
                    restored, info = lf.restore_observer(env,ds,101,"load_filter","forcing",name)
                    self.assertEqual(info,summary)
                    self.assertFalse(restored.training)
                    causal = Causal(restored)
                    for k in range(2):
                        estimate, reading = causal.update(k,y[:,k],torch.ones_like(y[:,k]),torch.zeros(3,8))
                        torch.testing.assert_close(estimate,reading)
                        self.assertTrue(bool(torch.isfinite(reading).all()))
            self.assertEqual(len(set(ids)),len(ids))
            path = Path(summary["path"])
            obj = common.load(path)
            obj["model"] = {k:v.clone() for k,v in obj["model"].items()}
            obj["model"]["weight"][0,0] += 1.
            common.atomic(path,obj)
            with self.assertRaisesRegex(ValueError,"content mismatch"):
                lf.restore_observer(env,ds,42,"load_filter","forcing",summary["sensors"])

    def test_invalid_protocol_rejected_before_loading(self):
        for changed in ({"env":"ks"}, {"sensors":"shifted"}, {"seed":101},
                        {"coverage":"extended"}, {"objective":"direct"}, {"device":"cuda"}):
            args = dict(env="turb",ds=42)
            args.update(changed)
            self.assertRaises(ValueError,lf.train,None,**args)


if __name__ == "__main__":
    unittest.main()
