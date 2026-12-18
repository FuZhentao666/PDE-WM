"""Small CPU checks for the W10-E external protocol. No full experiments here."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pde_wm.wave10 import common, external as cg, external_candidate as candidate
from pde_wm.wave10.filters import FrozenFilter
from scripts import summarize_wave10_external as report


class ProtocolTests(unittest.TestCase):
    def test_horizon_interaction_is_paired_within_trajectory(self):
        rows = []
        for env in cg.ENV_IDS:
            for m, seeds in (("linear", [42]), ("dmdc16", [42]), ("ph", [101, 102, 103])):
                for seed in seeds:
                    item = dict(task=dict(env=env, layout="all", mode="adaptive", method=m, seed=seed),
                                by_horizon={})
                    for horizon, zero, ratio in ((20, [4., 8.], .75), (100, [12., 16.], 1.25)):
                        cost = [j * (ratio if m == "ph" else 1.) for j in zero]
                        item["by_horizon"][str(horizon)] = dict(raw_cost=cost, field_cost=cost, zero_cost=zero,
                                                               effort_cost=[0., 0.])
                    rows.append(item)
        r = report.horizon_effects(rows, 15)["results"]["cg_ks"]
        contrast = next(d for d in r["interactions"] if d["method"] == "ph" and d["reference"] == "linear")
        self.assertEqual(contrast["change_pp"], dict(estimate=-50., ci95=[-50., -50.]))
        self.assertEqual(r["mean_cost_steps_21_100"]["ph"]["excess_field"], 5.)
        self.assertIn("e-", report._number(-.00006))

    def test_observer_proxy_and_clipping_order(self):
        gen = torch.Generator().manual_seed(17)
        b = torch.randn(32, 8, generator=gen) * .04
        b[:, -1].copy_(b[:, 0])  # The effort term regularizes an ambiguous input.
        w, hess = candidate.maps(b)
        z = torch.randn(5, 32, generator=gen)
        act = -(z @ w)
        normal = (z + act @ b.T) @ b + (.01/8) * act
        torch.testing.assert_close(normal, torch.zeros_like(normal), atol=2.e-6, rtol=0.)
        torch.testing.assert_close(hess, b.T @ b + (.01/8)*torch.eye(8))
        torch.testing.assert_close(candidate.half_action(torch.tensor([-3., -.2, .6, 2.])),
                                   torch.tensor([.6, .1, -.3, -.6]))

    def test_observer_comparison_grid(self):
        training = list(candidate.recipes("external_candidate_train"))
        evaluation = list(candidate.recipes("external_candidate_eval"))
        self.assertEqual((len(training), len(evaluation)), (27, 114))
        tasks = training + evaluation
        self.assertEqual(len(set(x["experiment_id"] for x in tasks)), len(tasks))
        self.assertTrue(all(t["updates"] == 800 and t["coverage"] == "offline" for t in tasks))
        rows = []
        for t in evaluation + list(cg.recipes("external_eval")):
            if t["env"] != "cg_ac":
                continue
            row = dict(task=t, by_horizon={"20": dict(raw_cost=[3., 2.], native_cost=[5., 6.],
                       physical_failure=[False]*2, latent_failure=[False]*2, zero_cost=[2., 3.],
                       zero_native=[6., 7.], zero_failure=[False]*2)})
            if "objective" in t or report._reference_subset([row]):
                rows.append(row)
        arms = report._arms(rows, 20)
        self.assertEqual(len(arms), 25)
        self.assertEqual(arms["all", "linear", "state"]["seeds"], [101, 102, 103])
        self.assertEqual(arms["all", "half", "adaptive_linear"]["seeds"], [42])
        self.assertIsNone(arms["all", "half", "direct"]["latent_failure"])
        pairs = list(report._candidate_contrasts(arms))
        self.assertEqual(len(set((a, b) for _, a, b in pairs)), len(pairs))
        self.assertIn(("observer_loss", ("blackout", "half", "contrast"), ("blackout", "half", "state")), pairs)
        self.assertIn(("mpc_dynamics", ("all", "ph", "contrast"), ("all", "linear", "contrast")), pairs)

    def test_matrix_and_seed_blocks(self):
        phases = [list(cg.recipes(p)) for p in report.PHASES]
        self.assertEqual(list(map(len, phases)), [3, 39, 15, 201, 63])
        ids = [x["experiment_id"] for jobs in phases for x in jobs]
        self.assertEqual(len(set(ids)), len(ids))
        reset = []
        for env in cg.ENV_IDS:
            for split, n in (("train", 160), ("val", 32), ("test", 64)):
                reset.extend(cg._seeds(env, cg.DATA_SEED, split, n)[0].tolist())
        self.assertEqual(len(set(reset)), len(reset))
        for task in phases[3]:
            self.assertEqual(task["n"], 64)
            self.assertEqual(task["horizon"], 100)
            self.assertEqual(task["method"] in cg.BASELINES, task["seed"] == 42)
            self.assertEqual(task["layout"] == "unobserved", task["mode"] == "prior_only")

    def test_blackout_and_sparse_layout(self):
        mask = cg._mask("blackout", 3, 100)
        for k, row in enumerate(mask.unbind(1)):
            missing = any(a <= k < a + 10 for a in (10, 40, 70))
            self.assertTrue(torch.all(row == int(not missing)))
        self.assertFalse(cg._mask("unobserved", 1, 2).any())
        self.assertEqual(cg._mask("partial4", 1, 20).shape, (1, 20, 4))
        self.assertNotEqual(cg.KEEP["partial4"], cg.KEEP["offset4"])

    def test_affine_lqr_agrees_with_dense_optimum(self):
        # Independent full-horizon least squares, including a nonzero drift and a post-action cost.
        gen = torch.Generator().manual_seed(412)
        draw = lambda *size: torch.randn(*size, generator=gen, dtype=torch.float64)
        a, b, f, z = .3 * draw(3, 3), .8 * draw(3, 2), .2 * draw(3), draw(3)
        for length in (1, 6):
            def trajectory(sequence):
                x, states = z, []
                for u in sequence.view(length, 2):
                    x = a @ x + b @ u + f
                    states.append(x)
                return torch.cat(states)
            zero = torch.zeros(length*2, dtype=torch.float64)
            drift = trajectory(zero)
            basis = torch.eye(len(zero), dtype=zero.dtype)
            mapping = torch.stack([trajectory(row) - drift for row in basis], dim=1)
            dense = torch.linalg.solve(mapping.T @ mapping + .005 * basis, -mapping.T @ drift)
            gain, bias = cg._affine_lqr(a, b, f, length)
            torch.testing.assert_close(-(gain @ z + bias), dense[:2], atol=1e-10, rtol=1e-10)

    def test_restricted_gain_and_hidden_measurement(self):
        gen = torch.Generator().manual_seed(56)
        mat = torch.eye(256)[::25][:10]
        train = dict(u=torch.randn(12, 6, 1, 256, generator=gen),
                     a=torch.randn(12, 5, 8, generator=gen), C=mat)
        anc = cg._anchor(train, 32)
        meta = dict(env=common.ENVS["cg_burgers"], spatial_dim=1, spatial_shape=[256], channels=1,
                    num_sensors=10, observable_dim=3, action_dim=8, noise_std=.5, horizon=5)
        net = cg.build_method(common.METHODS["linear"], meta, torch.device("cpu"))
        common.attach(net, anc)
        n = 3
        y = torch.randn(n, 10, generator=gen)
        keep = cg.KEEP["partial4"]
        mask = torch.zeros_like(y)
        mask[:, keep] = 1.
        prev = torch.zeros(n, 8)
        full = FrozenFilter(net)
        full_post = full.update(0, y, mask, prev)[0]
        fixed = net.belief_filter.k_fixed[:, keep].clone()
        cg._restrict(net, anc, keep)
        f = net.belief_filter
        self.assertTrue(torch.equal(f.r_obs_cov, anc["r_obs_cov"][keep][:, keep]))
        self.assertTrue(torch.equal(f.c_site, anc["c_site"][keep]))
        self.assertFalse(torch.allclose(fixed, f.k_fixed))
        small = FrozenFilter(net)
        post = small.update(0, y[:, keep], mask[:, keep], prev)[0]
        torch.testing.assert_close(full_post, post, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(full.p, small.p, atol=1e-6, rtol=1e-5)
        # An all-masked update is pure propagation, even with an arbitrary measurement.
        post1, aux = small.update(1, y[:, keep], torch.zeros(n, 4), prev)
        self.assertTrue(torch.equal(post1, aux["prior"]))
        no_obs = FrozenFilter(net, "prior_only")
        observed, prior, _ = cg._observe(no_obs, 0, prev, None, None, None, None)
        self.assertIsNone(observed)
        self.assertTrue(torch.equal(prior, f.mu0_prior.expand(n, -1)))
        prior2 = cg._observe(no_obs, 1, prev, None, None, None, None)[1]
        self.assertTrue(torch.equal(prior2, net.dynamics.forward_step(prior, prev, return_aux=False)[0]))

    def test_nonfinite_pair_retained(self):
        def arm(v, seeds):
            cost = np.asarray(v)
            return dict(raw_cost=cost, native_cost=cost*4., physical_failure=~np.isfinite(cost),
                        latent_failure=np.zeros_like(cost, dtype=bool), seeds=seeds)
        arms = {
            report.ZERO: arm([[2., 4., 3.]], []),
            ("all", "ph", "adaptive"): arm([[1., 4., 3.], [1., np.nan, 3.], [1., 2., 3.]], [101, 102, 103]),
            ("all", "linear", "adaptive"): arm([[2., 3., 2.]], [42]),
        }
        result = report._estimate(arms, 23)
        json.dumps(result, allow_nan=False)
        stat = result["groups"]["all/ph.adaptive"]["project"]
        self.assertEqual(stat["n_nonfinite"], 1)
        self.assertIsNone(stat["mean_gain_pct"]["estimate"])
        self.assertAlmostEqual(stat["observed_failure_rate"]["estimate"], 1/9)
        delta = next(r["project"] for r in result["paired"] if r["kind"] == "ph_vs_comparator")
        self.assertEqual(delta["n_nonfinite_pairs"], 1)
        self.assertEqual(delta["design"]["reference_rows"], 1)
        self.assertEqual(delta["design"]["trajectories_per_dataset"], 3)
        self.assertIsNone(delta["delta_gain_pp"]["estimate"])

    def test_failed_episode_does_not_advance_again(self):
        class Broken:
            step_count = 0
            state = np.zeros(256)

            def step(self, action):
                raise FloatingPointError("injected failure")
        state = torch.zeros(2, 256, dtype=torch.float64)
        action = torch.zeros(2, 8)
        valid = torch.tensor([True, False])
        x1, reward, done, trunc, bad = cg._advance([Broken(), None], state, action, valid, 1)
        self.assertEqual(bad.tolist(), [True, False])
        self.assertTrue(torch.isnan(x1).all() and torch.isnan(reward).all())
        self.assertFalse((done | trunc).any())

    def test_audit_rejects_reordered_inputs_and_sensor_changes(self):
        # A four-job fixture exercises audit logic without simulating 64 episodes.
        env = "cg_ac"
        tasks = {
            k: v for k, v in report._expected(report.PHASES).items()
            if v["env"] == env and (v["stage"] == "prepare"
                                    or (v["stage"] == "train" and v["method"] == "linear")
                                    or (v["stage"] == "eval" and v["layout"] == "all"
                                        and v["method"] in ("linear", "lqr32")))
        }
        self.assertEqual(len(tasks), 4)
        n = cg.TEST_SIZE
        ids, _, obs_seed = cg._seeds(env, cg.DATA_SEED, "test", n)
        pairing = {k: k for k in ("initial", "reset_seeds", "C", "noise", "zero", "zero_native")}
        sensors = list(range(0, 250, 25))
        audit = dict(observation_std=.5, process_cov=0., steps=100, sensors=sensors)
        anc, train = dict(A="one"), dict(u="two")
        anchor_id = common.ident(anc)
        info = dict(version=cg.VERSION, anchor=anc, anchor_id=anchor_id, split_sizes=[160, 32, n],
                    test_unique=n, all_initial_unique=dict(f32=256, f64=256),
                    meta=dict(noise_std=.5), audit=audit, train=train, test=pairing, dataset_sha256="123")
        training = dict(anchor_id=anchor_id, split_id=common.ident(train), dataset_seed=cg.DATA_SEED,
                        env=common.ENVS[env], method=common.METHODS["linear"],
                        seed=42, epochs=0, best_epoch=0, state_id="linear")
        frames = {}
        for h in (20, 100):
            frames[str(h)] = dict(raw_cost=[4.]*n, zero_cost=[5.]*n, gain_pct=[20.]*n, native_cost=[8.]*n,
                                  zero_native=[10.]*n, field_cost=[3.9]*n, effort_cost=[.1]*n,
                                  first_module=["ok"]*n, first_invalid=[-1]*n, first_physical=[-1]*n,
                                  first_latent=[-1]*n, physical_failure=[False]*n, latent_failure=[False]*n,
                                  terminated=[h == 100]*n, truncated=[False]*n, zero_terminated=[h == 100]*n,
                                  zero_truncated=[False]*n, zero_failure=[False]*n)
        records = {}
        for eid, task in tasks.items():
            cfg = {k: v for k, v in task.items() if k not in ("device", "experiment_id", "hypothesis", "kind")}
            r = dict(task=cfg)
            if task["stage"] == "prepare":
                r.update(protocol_info=info)
            elif task["stage"] == "train":
                r.update(training=training)
            else:
                r.update(reset_seeds=ids.tolist(), initial_ids=list(map(str, ids.tolist())), noise_std=.5,
                         evaluation_seed=obs_seed, dataset_sha256="123", audit=audit, native_limit=100,
                         sensors=sensors, pairing=pairing, pair_id=common.ident(pairing), sensor={},
                         sensor_id=common.ident({}), state_id="linear", anchor_id=anchor_id, latent_dim=32,
                         planner="projected_adam" if task["method"] == "linear" else "affine_lqr_clipped",
                         measurement_id="site", by_horizon=frames, action_sha256=eid)
            records[eid] = dict(data=r, canonical_sha256=common.ident(r))
        with patch.object(report, "_expected", return_value=tasks):
            self.assertEqual(len(report.audit(records)[0]), 2)
            last = list(records.values())[-1]
            row = last["data"]
            row["initial_ids"].reverse()
            last.update(canonical_sha256=common.ident(row))
            with self.assertRaisesRegex(ValueError, "Unpaired inputs"):
                report.audit(records)
            row["initial_ids"].reverse()
            row.update(measurement_id="shifted")
            last.update(canonical_sha256=common.ident(row))
            with self.assertRaisesRegex(ValueError, "C/R/K mismatch"):
                report.audit(records)


@unittest.skipUnless(importlib.util.find_spec("controlgym"), "Optional controlgym==1.0.0 is not installed")
class OfficialPackageTests(unittest.TestCase):
    def test_step_and_native_reset(self):
        for env, n_steps in zip(cg.ENV_IDS, (100, 100, 500)):
            ids = cg._seeds(env, cg.DATA_SEED, "test", 5)[0]
            episodes, start = cg._initial(env, ids)
            self.assertEqual(len(torch.unique(start, dim=0)), len(ids))
            original = cg.native(env, int(ids[0]))
            original.reset(seed=int(ids[0]))
            self.assertEqual(original.n_steps, n_steps)
            # Disable only this test observation's noise to identify its timestamp.
            original.sensor_noise_cov = 0.
            action = torch.linspace(-1., 1., 8).expand(5, -1)
            obs, reward, done, trunc, info = original.step(action[0].double().numpy())
            np.testing.assert_array_equal(obs, original.C @ start[0].numpy())
            nxt, cost, _, _, bad = cg._advance(episodes, start, action, torch.ones(5, dtype=torch.bool), 1)
            np.testing.assert_array_equal(info["state"], nxt[0].numpy())
            self.assertEqual(-reward, cost[0].item())
            self.assertFalse(done or trunc or bad.any())
            self.assertFalse(torch.equal(nxt[0], start[0]))

    def test_small_training_and_evaluation(self):
        with TemporaryDirectory() as temp, patch.multiple(
                cg, TRAIN_SIZE=8, VAL_SIZE=2, TEST_SIZE=2, TRAIN_LENGTH=5, EVAL_LENGTH=3):
            folder = Path(temp)
            with patch.multiple(common, ROOT=folder / "models", DATA=folder / "data"):
                opts = dict(env="cg_ac", ds=cg.DATA_SEED, protocol=cg.VERSION)
                info = cg.run(folder, stage="prepare", method="data", seed=cg.DATA_SEED, **opts)
                self.assertEqual(info["all_initial_unique"], {"f32": 12, "f64": 12})
                for method, seed in (("linear", 42), ("ph", 101)):
                    cg.run(folder, stage="train", method=method, seed=seed, epochs=int(seed != 42), **opts)
                data, ids = [], set()
                for m, mode in (("linear", "adaptive"), ("ph", "fixed"), ("dmdc16", "adaptive")):
                    res = cg.run(folder, stage="eval", method=m, seed=101 if m == "ph" else 42,
                                 mode=mode, layout="partial4", n=2, horizon=3, steps=2, length=3, **opts)
                    ids.add(res["pair_id"])
                    data.append(report._read(folder / "external.json"))
                    report._prefix_audit(data[-1], 3)
                self.assertEqual(len(ids), 1)
                self.assertEqual(data[0]["measurement_id"], data[1]["measurement_id"])
                self.assertNotEqual(data[1]["measurement_id"], data[2]["measurement_id"])
                candidate_cfg = dict(env="cg_ac", ds=cg.DATA_SEED, protocol=candidate.VERSION,
                                     sensors=candidate.SENSORS, updates=2, coverage="offline", device="cpu")
                for objective, method, controller in (("contrast", "linear", "mpc"), ("direct", "observer", "half"),
                                                      ("adaptive", "ph", "half")):
                    if objective != "adaptive":
                        candidate.run(folder, stage="train", seed=101, method=objective, objective=objective,
                                      **candidate_cfg)
                    res = candidate.run(folder, stage="eval", objective=objective, method=method, controller=controller,
                                        seed=101, layout="all", n=2, horizon=3, steps=2, length=3, **candidate_cfg)
                    self.assertIn(res["pair_id"], ids)
                    result = report._read(folder / "external_candidate.json")
                    report._prefix_audit(result, 3)
                    if objective == "direct":
                        self.assertEqual(result["by_horizon"]["3"]["relative_l2"], [None, None])
                        self.assertEqual(result["output_space"], "p")
                    if objective == "adaptive":
                        self.assertEqual(result["dynamics_id"], data[1]["state_id"])
                        self.assertIsNone(result["observer_id"])
                archive = folder / "records.jsonl.gz"
                records = {str(i): dict(data=r) for i, r in enumerate(data)}
                report._dump_archive(archive, records)
                self.assertEqual(report._load_archive(archive), records)
                data[0]["by_horizon"]["3"]["raw_cost"][0] += .1
                with self.assertRaisesRegex(ValueError, "Cost components"):
                    report._prefix_audit(data[0], 3)


if __name__ == "__main__":
    unittest.main()
