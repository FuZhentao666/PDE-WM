"""Check the withdrawal accounting, failure treatment and published summaries."""
from __future__ import annotations

from copy import deepcopy
import csv
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts import summarize_wave10_withdrawal as w


def telemetry(seed=42, stop=500, rate=.5, pair_id="paired"):
    """Synthetic additive stage cost. Only used to exercise the checked reader."""
    n = w.N
    zero, fee = 4., .01
    m = dict(n=n, offset=0, horizon=w.H, pair_id=pair_id, input_id="input-"+pair_id,
             evaluation_seed=740000+seed, period=.1, pde_dt=.01, pde_substeps=10,
             first_physical=[-1]*n, first_nonfinite=[-1]*n, first_module=[0]*n,first_latent=None, by_horizon={})
    for h in w.CHECKS:
        j0 = h*zero
        controlled = min(h,stop)
        j,action = j0-controlled*rate, controlled*fee
        m["by_horizon"][str(h)] = dict(n=n, zero_cost=[j0]*n, raw_cost=[j]*n,
                                       gain=[100*(j0-j)/j0]*n, state_cost=[j-action]*n,
                                       action_cost=[action]*n, physical_failures=0,n_nonfinite=0)
    return m


def source_record(cfg):
    d,s,env = cfg["ds"],cfg["seed"],cfg["env"]
    pair = f"{env}-{d}"
    zero = telemetry(d,0,pair_id=pair)
    metrics = dict(rows=dict(zero=zero), observer={}, input_id=zero["input_id"],
                   zero_id="zero-"+pair,evaluation_seed=740000+d)
    for i,target in enumerate(w.ARMS.values()):
        rate = (i+1)/8.
        row = telemetry(d,rate=rate,pair_id=pair)
        row["audit"] = dict(saving=[rate]*w.N, magnitude=[rate]*w.N, clipping=[0.]*w.N,
                            estimation=[0.]*w.N, drift=[0.]*w.N, response=[0.]*w.N)
        metrics["rows"][target] = row
        objective,coverage,*_ = target.split("_")
        metrics["observer"][target] = dict(env=env, ds=d, seed=s, sensors="default",
                                           objective=objective, coverage=coverage, updates=800,
                                           anchor_id="anchor-"+pair, stream_id=coverage,
                                           state_id=f"{target}-{s}-{pair}")
    return dict(experiment_id=cfg["experiment_id"],configuration=cfg,status="complete",
                metrics=metrics,source_sha256="mock-source")


def withdrawal_record(cfg,src):
    target=cfg["target"]
    row = src["rows"][target]
    rate = row["audit"]["saving"][0]
    metrics = dict(source_id=src["observer"][target]["state_id"],source_actions="a"*64,
                   validated_steps=sum(w.CUTS)*w.N, input_id=src["input_id"], zero_id=src["zero_id"],
                   evaluation_seed=src["evaluation_seed"],rows={},immediate={"0":[0.]*w.N})
    for c in w.CUTS:
        metrics["rows"][str(c)] = telemetry(cfg["ds"],c,rate,row["pair_id"])
    for a,b in w.BLOCKS:
        metrics["immediate"][str(b)] = [(b-a)*rate]*w.N
    return dict(experiment_id=cfg["experiment_id"],configuration=cfg,status="complete",
                metrics=metrics,source_sha256="mock-replay")


def registered():
    labels = (w.ENVS,w.DATA,w.SEEDS)
    sources = {x["experiment_id"]:source_record(x) for x in w.recipe("work_audit",*labels)}
    return list(sources.values())+[withdrawal_record(x,sources[x["source"]]["metrics"])
                                   for x in w.recipe("switch",*labels)]


class Accounting(TestCase):
    def test_single_stage_telescoping_in_slow_system(self):
        # The value of each prefix includes the entire subsequent zero-action trajectory.
        a = np.sin(.13*np.arange(w.H))/7.
        f = np.cos(.017*np.arange(w.H))*.02
        def costs(start,end,x,stop):
            total = 0.
            for t in range(start,end):
                u = a[t] if t < stop else 0.
                x = .93*x+u+f[t]
                total += x*x+.05*u*u
            return total
        x = .25
        saving, future = [],[]
        for t,u in enumerate(a):
            x0 = .93*x+f[t]
            x = x0+u
            saving.append(x0*x0-x*x-.05*u*u)
            future.append(costs(t+1,w.H,x0,0)-costs(t+1,w.H,x,0))
        j = np.array([costs(0,w.H,.25,c) for c in w.CUTS])[:,None]
        def sums(values):
            return np.array([sum(values[a:b]) for a,b in w.BLOCKS])[:,None]
        data = w.decompose(j,sums(saving),j[0])
        np.testing.assert_allclose(data["continuation"],sums(future),atol=1.e-11)
        np.testing.assert_allclose(data["net_pp"].sum(0),100.*(j[0]-j[-1])/j[0])
        np.testing.assert_allclose(data["net_per_horizon_step"].sum(0),(j[0]-j[-1])/w.H)
        np.testing.assert_allclose(np.average(data["net_per_action"],axis=0,weights=np.diff(w.CUTS)),
                                   (j[0]-j[-1])/w.H)

    def test_continuation_can_be_entirely_before_withdrawal(self):
        # x1=1+u0, x2=x1, x3=...=0, u0=-1. Add a constant at t=499.
        # Both nonzero cost changes occur in [0,10). The 490-step tail is identical.
        j = np.array([3.,1.,1.,1.,1.,1.])[:,None]
        d = np.array([1.,0.,0.,0.,0.])[:,None]
        x = w.decompose(j,d,j[0])
        self.assertEqual(x["continuation"][0,0],1.)
        self.assertEqual(x["net"][0,0],2.)
        self.assertEqual(x["prefix_gain_pct"][-1,0],200./3.)

    def test_mean_ratio_and_reversal(self):
        zero = np.array([10.,100.])
        j = np.stack([zero]+[np.array([11.,98.])]*5)
        d = np.ones_like(j[1:])
        x = w.decompose(j,d,zero)
        self.assertAlmostEqual(x["net_pp"][0].mean(),-4.)
        self.assertGreater(x["net"][0].mean(),0.)
        np.testing.assert_array_equal(x["reversal"][0],[1.,0.])
        with self.assertRaisesRegex(ValueError,"Zero path"):
            w.decompose(j,d,zero[::-1])
        d[0,0]=np.nan
        with self.assertRaisesRegex(ValueError,"Nonfinite"):
            w.decompose(j,d,zero)

    def test_reused_draws_for_paired_comparisons(self):
        shared = np.arange(24,dtype=float).reshape(2,3,4)
        data = {k:{"0-10":{"net_pp":shared+i}} for i,k in enumerate(w.ARMS)}
        result = w.infer(data,B=210,seed=3)
        absolute = result["Contrast"]["0-10"]["net_pp"]
        self.assertGreater(np.ptp(absolute["ci95"]),0.)
        self.assertGreaterEqual(np.ptp(absolute["bonferroni5"]),np.ptp(absolute["ci95"]))
        for d,k in enumerate(("State","Offline"),1):
            diff = result["Contrast-"+k]["0-10"]["net_pp"]
            np.testing.assert_allclose(diff["ci95"],[-d,-d],atol=1.e-12)
        shared[0,0,0]=np.inf
        data["State"]["0-10"]["net_pp"] = shared
        with self.assertRaisesRegex(ValueError,"complete panel"):
            w.infer(data,B=10)


class ReplayChecks(TestCase):
    def setUp(self):
        cfg=next(iter(w.recipe("switch",w.ENVS,w.DATA,w.SEEDS)))
        src=next(x for x in w.recipe("work_audit",w.ENVS,w.DATA,w.SEEDS) if x["experiment_id"]==cfg["source"])
        self.cfg = cfg
        self.src = source_record(src)["metrics"]
        self.m = withdrawal_record(cfg,self.src)["metrics"]

    def verify(self):
        return w.check_replay(self.cfg,self.m,self.src)

    def test_zero_matches_reference_and_saved_prefix(self):
        x,gap = self.verify()
        np.testing.assert_array_equal(x[:,0],np.diff(w.CUTS)/8)
        self.assertEqual(gap,0.)
        item = self.m["rows"]["100"]["by_horizon"]["50"]
        item["raw_cost"][0] += 1.
        item["gain"][0] -= 100./item["zero_cost"][0]
        with self.assertRaisesRegex(ValueError,"Replay differs"):
            self.verify()

    def test_reject_lost_action_identity(self):
        row = self.src["rows"][self.cfg["target"]]
        row["action_sha256"] = self.m["source_actions"]
        self.verify()
        self.m["source_actions"] = "0"*64
        with self.assertRaisesRegex(ValueError,"action digest"):
            self.verify()

    def test_reject_invalid_counterfactual_input(self):
        for key in ("source_id","zero_id","input_id","validated_steps"):
            with self.subTest(key=key),patch.dict(self.m,{key:"swapped"}),self.assertRaises(ValueError):
                self.verify()
        self.m["rows"]["10"]["pair_id"]="unrelated"
        with self.assertRaisesRegex(ValueError,"trajectory IDs"):
            self.verify()

    def test_reject_effort_after_stop(self):
        item=self.m["rows"]["50"]["by_horizon"]["200"]
        item["action_cost"][0] += 1.
        item["state_cost"][0] -= 1.
        with self.assertRaisesRegex(ValueError,"effort kept changing"):
            self.verify()

    def test_reject_nonlocal_or_nonfinite_segment(self):
        for bad in (1.,None,np.inf):
            self.m["immediate"]["100"][0] = bad
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                self.verify()
        self.m["immediate"]["100"][0] = 50./8
        self.m["immediate"]["0"][0] = .01
        with self.assertRaisesRegex(ValueError,"zero actions"):
            self.verify()

    def test_reject_wrong_five_term_sum(self):
        self.src["rows"][self.cfg["target"]]["audit"]["estimation"][2] = .1
        with self.assertRaisesRegex(ValueError,"Five-term"):
            self.verify()

    def test_reject_missing_or_extra_cut(self):
        for key in ("immediate","rows"):
            duplicate = deepcopy(self.m)
            duplicate[key]["75"] = duplicate[key].pop("50")
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,"registered intervals"):
                w.check_replay(self.cfg,duplicate,self.src)


class StudyChecks(TestCase):
    def test_full_registration_in_memory(self):
        with patch("pde_wm.wave10.study.read_records",return_value=registered()):
            summary,rows = w.build(".",B=31,seed=42)
        self.assertEqual(len(rows),270)
        self.assertEqual(len(summary["sources"]),54)
        self.assertIn("Turb",w.report(summary,rows))
        task = summary["tasks"]["turb"]
        c,s = task["Contrast"], task["State"]
        self.assertEqual(c["stop50"]["after_stop"]["estimate"],0.)
        self.assertEqual(c["stop50"]["prefix_gain_short_pct"]["estimate"],3.125)
        self.assertEqual(c["stop50"]["prefix_gain_pct"]["estimate"],.3125)
        self.assertEqual(s["all"]["net"]["estimate"],2*c["all"]["net"]["estimate"])
        self.assertEqual(c["all"]["continuation"]["estimate"],0.)
        self.assertEqual(task["Contrast-State"]["all"]["gain_pct"]["estimate"],-3.125)

    def test_missing_switch_fails_closed(self):
        with patch("pde_wm.wave10.study.read_records",return_value=registered()[:-1]):
            with self.assertRaisesRegex(ValueError,"missing registered jobs"):
                w.register(".")

    def test_swapped_target_or_checkpoint_fails(self):
        records = registered()
        records[-1]["metrics"]["source_id"]=records[-2]["metrics"]["source_id"]
        with patch("pde_wm.wave10.study.read_records",return_value=records):
            with self.assertRaisesRegex(ValueError,"Wrong checkpoint"):
                w.register(".")

    def test_missing_tail_has_no_unconditional_estimate(self):
        records = registered()
        replay = next(x for x in records if x["configuration"]["kind"]=="switch"
                      and x["configuration"]["env"]=="turb"
                      and x["configuration"]["target"]==w.ARMS["Contrast"])
        m = replay["metrics"]["rows"]["100"]
        m["first_physical"][23]=375
        m["first_nonfinite"][23]=376
        m["first_module"][23]=7
        h = m["by_horizon"]["500"]
        h.update(physical_failures=1,n_nonfinite=1)
        for k in ("gain","raw_cost","state_cost"):
            h[k][23]=None
        with patch("pde_wm.wave10.study.read_records",return_value=records):
            s,rows=w.build(".",B=111)
        full=s["tasks"]["turb"]
        c=full["Contrast"]
        for k in ("50-100","100-250"):
            self.assertIsNone(c[k]["net_pp"]["estimate"])
            self.assertIsNone(c[k]["continuation_pp"]["estimate"])
            self.assertIsNone(full["Contrast-State"][k]["net_pp"]["estimate"])
            self.assertEqual(c[k]["unidentified"]["estimate"],1./384)
            self.assertIsNotNone(c[k]["local_pp"]["estimate"])
            self.assertIsNotNone(full["State"][k]["net_pp"]["estimate"])
        self.assertEqual(c["50-100"]["numerical_rate"]["estimate"],1./384)
        self.assertEqual(c["100-250"]["numerical_rate"]["estimate"],0.)
        self.assertIsNone(c["stop100"]["prefix_gain_pct"]["estimate"])
        self.assertEqual(c["stop100"]["prefix_gain_short_pct"]["estimate"],3.125)
        self.assertEqual(c["bridge50-250"]["net_pp"]["estimate"],1.25)
        self.assertEqual(c["all"]["gain_pct"]["estimate"],3.125)
        paired=s["sensitivity"]["turb"]
        self.assertEqual(paired["Offline"]["all"]["gain_pct"]["n"],383)
        self.assertAlmostEqual(paired["Contrast"]["50-100"]["net_pp"]["estimate"],.3125)
        np.testing.assert_allclose(paired["Contrast-State"]["100-250"]["net_pp"]["ci95"],[-.9375]*2)
        bound=s["events"][0]["fixed_prefix_bound"]
        self.assertEqual(bound["last_checkpoint"],200)
        self.assertAlmostEqual(bound["max_mean_gain_pct"],.625+60./384)
        self.assertAlmostEqual(bound["max_preceding_net_pp"],.3125+60./384)
        self.assertAlmostEqual(bound["min_following_net_pp"],.9375-60./384)
        self.assertIn("383",w.report(s,rows))
        self.assertEqual(sum(x["net_pp"] is None for x in rows),2)

    def test_unreported_missing_value_blocks_analysis(self):
        records=registered()
        row=records[-1]["metrics"]["rows"]["250"]["by_horizon"]["500"]
        row["raw_cost"][2]=None
        with patch("pde_wm.wave10.study.read_records",return_value=records):
            with self.assertRaisesRegex(ValueError,"failure flags"):
                w.register(".")


class ArchiveChecks(TestCase):
    root=w.ROOT/"results"/"wave10_archive"/"withdrawal"

    @classmethod
    def setUpClass(cls):
        cls.data=json.loads((cls.root/"summary.json").read_text(encoding="utf-8"))

    def test_original_work_endpoints_and_sources(self):
        work=json.loads((self.root.parent/"work"/"summary.json").read_text(encoding="utf-8"))
        w.check_work(self.data,work)
        self.assertEqual(self.data["design"]["B"],20000)
        self.assertEqual(len(self.data["sources"]),54)
        self.assertEqual(len({x["source"] for x in self.data["sources"]}),18)
        self.assertEqual(sum(x["validated_prefix_steps"] for x in self.data["sources"]),54*64*sum(w.CUTS))
        self.assertEqual(len(self.data["events"]),1)
        event=self.data["events"][0]
        self.assertEqual((event["dataset"],event["training"],event["index"],event["first_nonfinite"]),
                         (42,103,23,376))
        self.assertTrue(event["fixed_prefix_bound"]["max_preceding_net_pp"] < 0)

    def test_output_tables_keep_missing_estimates_blank(self):
        for pop,name in (("tasks","intervals.csv"),("sensitivity","finite_pairs.csv")):
            expected={(env,label,period,k):v for env,task in self.data[pop].items()
                      for label,p in task.items() for period,stats in p.items() for k,v in stats.items()}
            with (self.root/name).open(encoding="utf-8",newline="") as file:
                for row in csv.DictReader(file):
                    score=expected.pop(tuple(row[k] for k in ("env","label","period","metric")))
                    self.assertEqual(int(row["n"]),384 if pop=="tasks" else 383)
                    for k,x in zip(("estimate","lo95","hi95"),[score["estimate"],*score["ci95"]]):
                        if x is None:
                            self.assertEqual(row[k],"")
                            self.assertEqual(row["identified"],"False")
                        else:
                            self.assertEqual(float(row[k]),x)
                            self.assertEqual(row["identified"],"True")
            self.assertFalse(expected)
        with (self.root/"per_seed.csv").open(encoding="utf-8",newline="") as file:
            rows=list(csv.DictReader(file))
        self.assertEqual(len(rows),270)
        self.assertEqual([(x["start"],x["stop"]) for x in rows if not x["net_pp"]],[("50","100"),("100","250")])

    def test_finite_and_full_telescoping(self):
        for pop in ("tasks","sensitivity"):
            for env,task in self.data[pop].items():
                for arm,p in task.items():
                    full=p["all"]["gain_pct"]["estimate"]
                    coarse=("0-10","10-50","bridge50-250","250-500")
                    self.assertAlmostEqual(sum(p[k]["net_pp"]["estimate"] for k in coarse),full)
                    five=[q["net_pp"]["estimate"] for q in w.blocks(task,arm)]
                    undefined=pop=="tasks" and env=="turb" and arm.startswith("Contrast")
                    self.assertEqual(five.count(None),2 if undefined else 0)
                    if not undefined:
                        self.assertAlmostEqual(sum(five),full)
                    for term in ("net","local","continuation"):
                        self.assertAlmostEqual(sum(p[k][term]["estimate"] for k in coarse),
                                               p["all"][term]["estimate"],places=8)
