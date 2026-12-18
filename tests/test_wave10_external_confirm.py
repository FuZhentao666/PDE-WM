"""Synthetic-only confirmation smoke tests. Never call a real simulator or confirmation dataset."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pde_wm.wave10 import common, external as cg, external_confirm as cf
from scripts import summarize_wave10_external_confirm as report


def _bank(env, ds):
    assert ds in (5, 6, 7)
    splits = [("train", "train", cg.TRAIN_SIZE), ("validation", "val", cg.VAL_SIZE), ("test", "test", cf.N)]
    anchor = dict(b_lin=f"fake-B-{env}-{ds}")
    rows = {}
    bank = {}
    for name, split, n in splits:
        ids, _, obs = cg._seeds(env, ds, split, n)
        rows[name] = [f"fake-{i}" for i in ids.tolist()]
        bank[name] = dict(reset_seeds=common.tensor_id(ids))
    pair = dict(initial="fake", C="matrix", zero="fake-z", zero_native="native-z", **bank["test"])
    bank["test"] = pair
    audit = dict(controlgym="1.0.0", steps=500 if env == "cg_ks" else 100, observation_std=.5, process_cov=0.,
                 sensors=list(range(0, 250, 25)))
    sizes = [n for _, _, n in splits]
    return dict(plan_id=common.ident(cf.plan()), version=cg.VERSION, dataset_seed=ds,
                meta=dict(env=common.ENVS[env], confirmation=cf.VERSION, noise_std=.5),
                anchor=anchor, anchor_id=common.ident(anchor), audit=audit, split_sizes=sizes,
                all_initial_unique=dict(f32=sum(sizes), f64=sum(sizes)), initial_ids=rows,
                test_unique=cf.N, evaluation_seed=obs, pairing=pair, sensor=dict(mask="all"),
                map_id="proxy", dataset_sha256="fake-dataset", classical=dict(K="fake"), **bank)


def _scores(h, arm, env, seed):
    n = cf.N
    z = np.arange(1., n+1.)*h
    cost = z * ((.8 if arm == "half.direct" else .9) + .0001*seed)
    yes = [env != "cg_ks" and h == 100]*n
    no = [False]*n
    return dict(raw_cost=cost.tolist(), zero_cost=z.tolist(), gain_pct=(100*(1-cost/z)).tolist(),
                field_cost=(cost-h*.0002).tolist(), effort_cost=[h*.0002]*n, native_cost=(100*cost).tolist(),
                zero_native=(100*z).tolist(), relative_l2=[None if arm == "half.direct" else 1.]*n,
                saturation=[0.]*n, physical_failure=no, latent_failure=no, first_invalid=[-1]*n,
                first_physical=[-1]*n, first_latent=[-1]*n, first_module=["ok"]*n,
                terminated=yes, truncated=no, zero_terminated=yes, zero_truncated=no, zero_failure=no)


def _fixture(expected):
    data, banks = {}, {}
    for eid, task in expected.items():
        t = cf.task_config(task)
        env, ds, stage, seed = (t[k] for k in ("env", "ds", "stage", "seed"))
        assert ds in (5, 6, 7) and seed in (1, 2, 3, 4, 5, 6, 7, 42)
        row = dict(task=t, execution_sources=dict(code="dummy"))
        key = env, ds
        if stage == "prepare":
            row["protocol_info"] = banks[key] = _bank(env, ds)
        else:
            bank = banks[key]
            method = t["method"]
            if stage == "train":
                row["training"] = dict(method=common.METHODS[method], env=common.ENVS[env], dataset_seed=ds,
                                       seed=seed, epochs=t["epochs"], best_epoch=0, state_id=f"{method}-{seed}",
                                       anchor_id=bank["anchor_id"], split_id=common.ident(bank["train"]))
            elif stage == "observer":
                row["map_id"] = bank["map_id"]
                row["training"] = dict(**t, final=dict(step=t["updates"]), state_id=f"observer-{method}-{seed}",
                                       anchor_id=bank["anchor_id"], stream_id=common.ident(bank["train"]),
                                       rows=cg.TRAIN_SIZE*(cg.TRAIN_LENGTH+1))
            else:
                arm = t["arm"]
                row.update({k: bank[k] for k in ("pairing", "sensor", "dataset_sha256", "evaluation_seed",
                                                   "audit", "anchor_id")})
                row.update(pair_id=common.ident(bank["pairing"]), sensor_id=common.ident(bank["sensor"]),
                           initial_ids=bank["initial_ids"]["test"], reset_seeds=cg._seeds(env, ds, "test", cf.N)[0].tolist(),
                           noise_std=.5, sensors=bank["audit"]["sensors"], native_limit=bank["audit"]["steps"],
                           action_sha256="action", by_horizon={str(h): _scores(h, arm, env, seed) for h in cf.HORIZONS})
                if arm.startswith("half."):
                    learned = method == "observer"
                    row.update(observer_id=f"observer-{t['objective']}-{seed}" if learned else None,
                               dynamics_id=None if learned else "linear-42", map_id=bank["map_id"],
                               stream_id=common.ident(bank["train"]), output_space="p" if arm == "half.direct" else "z")
                else:
                    classic = arm == "dmdc16"
                    if classic:
                        row["anchor_id"] = common.ident(bank["classical"])
                    row.update(state_id=row["anchor_id"] if classic else f"{method}-{seed}",
                               latent_dim=16 if classic else 32, measurement_id="fake",
                               planner="affine_lqr_clipped" if classic else "projected_adam")
        data[eid] = dict(data=row, canonical_sha256=common.ident(row))
    return data


class ConfirmTests(unittest.TestCase):
    def setUp(self):
        for context in (patch.multiple(cf, DATA_SEEDS=(5, 6, 7), TRAIN_SEEDS=(1, 2, 3, 4, 5), N=4),
                        patch.multiple(cg, TRAIN_SIZE=8, VAL_SIZE=2, TRAIN_LENGTH=5),
                        patch.object(cg, "native", side_effect=AssertionError("Simulator forbidden in this test"))):
            context.start()
            self.addCleanup(context.stop)

    def test_synthetic_panel(self):
        self.assertEqual([len(list(cf.recipes(p))) for p in cf.PHASES], [9, 189, 135, 387])
        tasks = report._expected()
        data = _fixture(tasks)
        rows, audit = report.audit(data, tasks)
        self.assertEqual(audit["jobs"], 720)
        self.assertEqual(len(rows), 387)
        groups = report.panels(rows, "cg_ac", 100)
        self.assertEqual(groups["linear"]["cost"].shape, (3, 1, 4))
        self.assertEqual(groups["half.state"]["cost"].shape, (3, 5, 4))
        self.assertIsNone(groups["half.direct"]["latent"])
        result = report._estimate(groups, B=51)
        json.dumps(result, allow_nan=False)
        primary = [p for p in result["paired"] if "adjusted_project_gain_pp" in p]
        self.assertEqual(len(primary), 3)
        first = primary[0]
        self.assertEqual(first["adjusted_project_gain_pp"]["sign"], "positive")
        self.assertEqual(first["project"]["design"]["reference_rows"], 1)
        self.assertEqual(first["project"]["design"]["training"], 5)
        self.assertIn("H100", report._markdown({e: {"20": result, "100": result} for e in cg.ENV_IDS}))
        self.assertEqual(len(report._seed_table(rows).splitlines()), 775)
        bad = next(v for v in data.values() if v["data"]["task"].get("arm") == "half.direct")
        bad["data"]["reset_seeds"].reverse()
        bad["canonical_sha256"] = common.ident(bad["data"])
        with self.assertRaisesRegex(ValueError, "Reordered"):
            report.audit(data, tasks)
        del data[next(iter(data))]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            report.audit(data, tasks)

    def test_synthetic_training_bank_roundtrip(self):
        def synthetic(env, ds, split, n, horizon):
            assert ds in (5, 6, 7)
            ids, _, obs = cg._seeds(env, ds, split, n)
            gen = torch.Generator().manual_seed({"train": 71, "val": 73, "test": 79}[split])
            u = torch.randn(n, horizon+1, 1, 256, generator=gen)
            out = dict(reset_seeds=ids, obs_seed=obs, initial=u[:, 0, 0].double(),
                       noise=torch.randn(n, horizon+1, 10, generator=gen), C=torch.eye(256)[::25][:10].double())
            if split == "test":
                out.update(zero=torch.ones(n, horizon), zero_native=torch.ones(n, horizon)*256)
            else:
                out.update(u=u, a=torch.randn(n, horizon, 8, generator=gen))
            return out

        with TemporaryDirectory() as tmp, patch.multiple(common, ROOT=Path(tmp)/"model", DATA=Path(tmp)/"data"):
            audit = _bank("cg_ac", 5)["audit"]
            with patch.object(cg, "_native_audit", return_value=audit), patch.object(cg, "_split", side_effect=synthetic):
                task = next(t for t in cf.recipes(cf.PHASES[0]) if t["env"] == "cg_ac")
                config = cf.task_config(task)
                run = cf.run(Path(tmp), **config)
                self.assertEqual(run["canonical_sha256"], cf.run(Path(tmp), **config)["canonical_sha256"])
                check = report._read(Path(tmp)/"external_confirm.json")
                report._audit_bank(check["protocol_info"], "cg_ac", 5, set())
                self.assertEqual(run["execution_id"], common.ident(check["execution_sources"]))
                with self.assertRaisesRegex(ValueError, "Unregistered"):
                    cf.run(Path(tmp), **dict(config, n=16))

    def test_paired_multiplicity_and_invalid_gains(self):
        rng = np.random.default_rng(61)
        d = rng.normal(size=(3, 5, 8))
        b, seed = 113, 914
        rd, rs, rt = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
        ids, seeds = rd.integers(3, size=(b, 3)), rs.integers(5, size=(b, 5))
        trajectories = rt.integers(8, size=(b, 3, 8))
        draws = np.array([np.mean([d[ids[i, j]][np.ix_(seeds[i], trajectories[i, j])].mean()
                                  for j in range(3)]) for i in range(b)])
        pointwise = np.quantile(draws, [.025, .975])
        result = report.family_interval(d, pointwise, B=b, seed=seed)
        np.testing.assert_allclose(result["interval"], np.quantile(draws, [.05/18, 1-.05/18]))
        d[1, 3, 6] = np.nan
        self.assertIsNone(report.family_interval(d, None, B=b, seed=seed)["interval"])

    def test_lf_and_archive_integrity(self):
        self.assertEqual(cf.lf_digest(report.PREREG), cf.PREREG_SHA256)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "results.csv"
            file.write_bytes(b"line1\r\nline2\r\n")
            before = cf.lf_digest(file)
            info = dict(plan_id="fake", manifest_id="test", execution_id="fixture")
            report._seal(root, [file.name], info)
            manifest = report._read(root/"manifest.json")
            self.assertEqual(file.read_bytes(), b"line1\nline2\n")
            self.assertEqual(before, manifest["files"][file.name])
            self.assertNotIn(b"\r", (root/"manifest.json").read_bytes())
            records = dict(sample=dict(data=dict(value=42)))
            report._save_archive(root/"a.gz", records)
            report._save_archive(root/"b.gz", records)
            self.assertEqual(common.sha(root/"a.gz"), common.sha(root/"b.gz"))
            self.assertEqual(report._load_archive(root/"a.gz"), records)


if __name__ == "__main__":
    unittest.main()
