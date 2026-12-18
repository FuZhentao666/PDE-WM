"""Synthetic fixed-action checks and internal consistency of the published audit."""
from __future__ import annotations

import numpy as np
from unittest import TestCase
from unittest.mock import patch

from scripts import summarize_wave10_withdrawal_refine as w


def row(cfg,cut,meta,pair):
    n,off=cfg["n"],cfg.get("offset",0)
    dev,r=w.LEVELS[w.level(cfg)]
    z=4.+.5/r
    saving=.125+.01/r
    result=dict(pair_id=pair,input_id=meta["input_id"],evaluation_seed=meta["evaluation_seed"],n=n,
                offset=off,horizon=w.H,period=w.PERIOD,pde_dt=w.DT/r,pde_substeps=w.SUBSTEPS*r,
                first_latent=None,first_module=[0]*n,first_physical=[-1]*n,first_nonfinite=[-1]*n,
                by_horizon={})
    for h in w.CHECKS:
        j0=z*h
        j=j0-min(cut,h)*saving
        fee=.01*min(h,cut)
        result["by_horizon"][str(h)]=dict(n=n,zero_cost=[j0]*n,raw_cost=[j]*n,
                                          gain=[100*(j0-j)/j0]*n,action_cost=[fee]*n,state_cost=[j-fee]*n,
                                          n_nonfinite=0,n_zero_invalid=0,physical_failures=0)
    return result


def replay(cfg):
    dev,r=w.LEVELS[w.level(cfg)]
    d,s=cfg["ds"],cfg["seed"]
    off,n=cfg.get("offset",0),cfg["n"]
    inp=w.digest(["input",d])
    zero=w.digest(["zero",dev,d,off,r])
    pair=w.digest(dict(inputs=inp,zero=zero,range=[off,off+n],dt=w.DT/r,device=dev))
    m=dict(rows={},device_name="cpu" if dev=="cpu" else "synthetic",
           evaluation_seed=740000+d,source_actions=w.digest(["actions",d,s]),
           input_id=inp,zero_id=zero,source_id=w.digest(["checkpoint",d,s]))
    if cfg["kind"]=="switch":
        m["validated_steps"]=n*sum(w.CUTS)
        m["immediate"]={"0":[0.]*n}
        for a,b in zip(w.CUTS,w.CUTS[1:]):
            m["immediate"][str(b)]=[(b-a)*.135]*n
    else:
        m["executed"]=w.digest(["executed",d,s,off,n])
    m["rows"]={str(c):row(cfg,c,m,pair) for c in w.CUTS}
    return m


def failure(m,cut=100,i=23):
    x=m["rows"][str(cut)]
    x["first_physical"][i]=375
    x["first_nonfinite"][i]=376
    x["first_module"][i]=7
    u=x["by_horizon"]["500"]
    u.update(n_nonfinite=1,physical_failures=1)
    for key in ("raw_cost","gain","state_cost"):
        u[key][i]=None


def original(cfg,source):
    d,s=cfg["ds"],cfg["seed"]
    z=source["rows"]["0"]
    row500=dict(source["rows"]["500"])
    row500["audit"]=dict(saving=[.135]*64,magnitude=[.135]*64,clipping=[0.]*64,drift=[0.]*64,
                          estimation=[0.]*64,response=[0.]*64)
    observer=dict(env="turb",ds=d,seed=s,updates=800,sensors="default",objective="contrast",
                  coverage="extended",anchor_id=f"anchor-{d}",stream_id=f"stream-{d}",state_id=source["source_id"])
    return dict(rows={"zero":z,w.TARGET:row500},observer={w.TARGET:observer},input_id=source["input_id"],
                zero_id=source["zero_id"],evaluation_seed=source["evaluation_seed"])


def fixtures():
    audit,old,new=w.specs()
    items=[]
    sources={}
    for cfg in old+new+audit:
        if cfg["kind"]=="panel":
            m=original(cfg,sources[cfg["experiment_id"]])
        else:
            m=replay(cfg)
            if cfg["kind"]=="switch":
                sources[cfg["source"]]=m
                if (cfg["ds"],cfg["seed"])==(42,103):
                    failure(m)
        items.append(dict(experiment_id=cfg["experiment_id"],configuration=cfg,status="complete",
                          source_sha256="mock",metrics=m))
    return items


class Validation(TestCase):
    def setUp(self):
        _,old,new=w.specs()
        self.cfg=next(c for c in new if c["offset"]==16 and c["refine"]==2)
        source=next(c for c in old if c["experiment_id"]==self.cfg["source"])
        self.src=replay(source)
        self.m=replay(self.cfg)

    def verify(self):
        return w.check_job(self.cfg,self.m,self.src)

    def test_same_clock_and_actions(self):
        pair,gap,events=self.verify()
        self.assertEqual(pair,self.m["rows"]["0"]["pair_id"])
        self.assertEqual(gap,0.)
        self.assertFalse(events)

    def test_clock_requires_both_step_and_duration(self):
        for change in (dict(pde_dt=.0025,pde_substeps=40),dict(period=.2),dict(pde_substeps=40)):
            with self.subTest(change=change),patch.dict(self.m["rows"]["100"],change):
                with self.assertRaisesRegex(ValueError,"Physical time"):
                    self.verify()

    def test_wrong_identity_or_offset_is_rejected(self):
        for k in ("source_id","input_id","source_actions","evaluation_seed","zero_id","executed"):
            with self.subTest(k=k),patch.dict(self.m,{k:"swapped"}),self.assertRaises(ValueError):
                self.verify()
        self.m["rows"]["50"]["offset"]=0
        with self.assertRaisesRegex(ValueError,"slice"):
            self.verify()

    def test_action_change_is_rejected_even_if_total_matches(self):
        item=self.m["rows"]["50"]["by_horizon"]["200"]
        item["action_cost"][0]+=.1
        item["state_cost"][0]-=.1
        with self.assertRaisesRegex(ValueError,"Executed effort"):
            self.verify()

    def test_missing_control_is_not_zero_cost(self):
        failure(self.m,100,7)
        _,_,events=self.verify()
        self.assertEqual(len(events),1)
        self.assertEqual(events[0]["index"],23)
        self.assertEqual(events[0]["first_nonfinite"],376)
        self.m["rows"]["100"]["by_horizon"]["500"]["raw_cost"][7]=0.
        with self.assertRaisesRegex(ValueError,"Undefined cost"):
            self.verify()

    def test_zero_denominator_masks_every_gain(self):
        for c in w.CUTS:
            q=self.m["rows"][str(c)]["by_horizon"]["500"]
            q["zero_cost"][0]=0.
            q["gain"][0]=None
            q.update(n_zero_invalid=1,n_nonfinite=1)
            if c==0:
                q["raw_cost"][0]=q["state_cost"][0]=0.
        self.verify()
        self.m["rows"]["100"]["by_horizon"]["500"]["n_zero_invalid"]=0
        with self.assertRaisesRegex(ValueError,"Undefined cost"):
            self.verify()

    def test_preserve_physical_warning_on_finite_run(self):
        rec=self.m["rows"]["50"]
        rec["first_physical"][2]=422
        rec["by_horizon"]["500"]["physical_failures"]=1
        _,_,events=self.verify()
        self.assertEqual(events[0]["index"],18)
        self.assertEqual(events[0]["first_nonfinite"],-1)


class Integration(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records=fixtures()

    def test_checked_development_only_and_all_computations(self):
        with patch("pde_wm.wave10.study.read_records",return_value=self.records) as read:
            s,rows=w.build(".",B=41)
        read.assert_called_once_with(".",["dev_turb"])
        self.assertEqual((len(s["provenance"]),len(rows),len(s["focus"])),(90,216,180))
        self.assertEqual(len(s["events"]),1)
        self.assertEqual(s["complete"],383)
        self.assertEqual(s["excluded"],[dict(dataset=42,training=103,index=23)])
        bound=s["fixed_prefix_bounds"][0]
        self.assertEqual(bound["last_finite_checkpoints"],[200])
        self.assertAlmostEqual(bound["max_mean_gain_pct"],.6+60./384)
        self.assertAlmostEqual(bound["max_previous_contribution_pp"],.3+60./384)
        self.assertAlmostEqual(bound["min_next_contribution_pp"],.9-60./384)
        self.assertEqual(sum(r["solver_substeps"] for r in s["budget"]),645120000)
        self.assertEqual(sum(r["control_steps"] for r in s["budget"]),6912000)
        self.assertEqual(sum(r["jobs"] for r in s["budget"]),90)
        f=s["full"]
        self.assertIsNone(f["BW1"]["stop100"]["gain_pct"]["estimate"])
        self.assertAlmostEqual(f["BW1"]["stop100"]["short_gain_pct"]["estimate"],3.)
        self.assertIsNone(f["BW1"]["50-100"]["net_pp"]["estimate"])
        self.assertIsNone(f["BW2-BW1"]["stop100"]["gain_change_pp"]["estimate"])
        self.assertAlmostEqual(f["BW1"]["50-250"]["net_pp"]["estimate"],1.2)
        self.assertAlmostEqual(f["BW1"]["stop50"]["after_pp"]["estimate"],0.)
        self.assertAlmostEqual(f["BW1"]["stop100"]["numerical"]["estimate"],1/384)
        for level in w.LEVELS:
            self.assertEqual(s["sensitivity"][level]["stop50"]["gain_pct"]["n"],383)
        self.assertAlmostEqual(s["sensitivity"]["BW1"]["stop100"]["gain_pct"]["estimate"],.6)
        for pair in ("CPU4-CPU1","BW4-BW2","CPU2-BW2"):
            z=f[pair]["stop500"]
            self.assertAlmostEqual(z["gain_change_pp"]["estimate"],
                                   z["saving_change_ref_pp"]["estimate"]+z["denominator_change_pp"]["estimate"])
        self.assertEqual(f["CPU4-BW4"]["stop500"]["rms_change_pp"]["estimate"],0.)

    def test_missing_partial_cpu_batch_is_fatal(self):
        records=[r for r in self.records if r["configuration"].get("offset")!=48]
        with patch("pde_wm.wave10.study.read_records",return_value=records):
            with self.assertRaisesRegex(ValueError,"missing registered"):
                w.register(".")

    def test_changed_action_digest_between_refinements(self):
        item=next(x for x in self.records if x["configuration"].get("offset")==16
                  and x["configuration"].get("refine")==2)
        with patch.dict(item["metrics"],executed=w.digest(["other"])), \
             patch("pde_wm.wave10.study.read_records",return_value=self.records):
            with self.assertRaisesRegex(ValueError,"executed"):
                w.register(".")

    def test_crossed_draws_and_missing_column(self):
        shared=np.arange(24,dtype=float).reshape(2,3,4)
        partial=shared+.5
        partial[0,1,2]=np.nan
        data={("x","p"):dict(a=shared,b=partial,c=shared+1)}
        full=w.infer(data,200)["x"]["p"]
        self.assertIsNone(full["b"]["estimate"])
        self.assertGreater(np.ptp(full["a"]["ci95"]),0.)
        np.testing.assert_allclose(np.subtract(full["c"]["ci95"],full["a"]["ci95"]),1.)
        keep=np.isfinite(partial)
        conditional=w.infer(data,200,mask=keep)["x"]["p"]
        self.assertEqual(conditional["a"]["n"],23)
        self.assertAlmostEqual(conditional["a"]["estimate"],shared[keep].mean())
        np.testing.assert_allclose(np.subtract(conditional["b"]["ci95"],conditional["a"]["ci95"]),.5)

    def test_crossed_conditional_ci_from_independent_loop(self):
        # Resample the dataset labels, training labels and nested scenarios
        # with the same three independent streams as the study bootstrap.
        xyz=np.arange(2*3*9,dtype=float).reshape((2,3,9))**2
        mask=np.ones_like(xyz,dtype=bool)
        mask[0,2,6]=False
        xyz[~mask]=np.nan
        B,seed=71,27
        rd,rs,rn=map(np.random.default_rng,np.random.SeedSequence(seed).spawn(3))
        indexes=zip(rd.integers(2,size=(B,2)),rs.integers(3,size=(B,3)),rn.integers(9,size=(B,2,9)))
        draws=[]
        for ds,training,paths in indexes:
            sample=[xyz[d,t,j] for d,path in zip(ds,paths) for t in training for j in path if mask[d,t,j]]
            draws.append(np.mean(sample))
        z=w.infer({("pair","stop100"):dict(stat=xyz)},B,seed,mask)["pair"]["stop100"]["stat"]
        np.testing.assert_allclose(z["ci95"],np.quantile(draws,[.025,.975]),rtol=1.e-13)

    def test_all_column_rejection_requires_explicit_filter(self):
        x=np.arange(24,dtype=float).reshape(2,3,4)
        x[1,1,1]=np.nan
        z=w.infer({("pair","stop100"):dict(stat=x)},B=50)
        self.assertEqual(z["pair"]["stop100"]["stat"]["ci95"],[None,None])
        with self.assertRaisesRegex(ValueError,"shared finite-pair"):
            w.infer({("pair","stop100"):dict(stat=x)},B=50,mask=np.ones_like(x,bool))


class Published(TestCase):
    @classmethod
    def setUpClass(cls):
        import json
        cls.out=w.ROOT/"results"/"wave10_archive"/"withdrawal_refine"
        cls.s=json.loads((cls.out/"summary.json").read_text(encoding="utf-8"))

    def test_design_and_nominal_work(self):
        self.assertEqual(self.s["design"]["B"],20000)
        self.assertEqual(len(self.s["provenance"]),90)
        self.assertEqual(sum(r["solver_substeps"] for r in self.s["budget"]),645120000)
        self.assertEqual(self.s["n"],384)
        self.assertEqual(len(self.s["excluded"]),384-self.s["complete"])
        self.assertEqual(len(self.s["focus"]),180)
        for d in w.DATA:
            for training in w.SEEDS:
                rows=[r for r in self.s["provenance"] if (r["dataset"],r["training"])==(d,training)]
                self.assertEqual(len({r["source_actions"] for r in rows}),1)
                self.assertEqual(len({r["input_id"] for r in rows}),1)
                self.assertEqual(len({r["checkpoint"] for r in rows}),1)
                for off in range(0,w.N,16):
                    cpu={r["executed"] for r in rows if r["level"].startswith("CPU") and r["offset"]==off}
                    self.assertEqual(len(cpu),1)

    def test_paired_changes_and_denominator_identity(self):
        for pop in ("full","sensitivity"):
            task=self.s[pop]
            for left,right in w.PAIRS:
                difference=task[left+"-"+right]
                for c in w.CUTS:
                    k=f"stop{c}"
                    x=task[left][k]["gain_pct"]["estimate"]
                    y=task[right][k]["gain_pct"]["estimate"]
                    z=difference[k]
                    delta=z["gain_change_pp"]["estimate"]
                    if x is None or y is None:
                        self.assertIsNone(delta)
                    else:
                        self.assertAlmostEqual(x-y,delta)
                        self.assertLessEqual(abs(delta),z["abs_change_pp"]["estimate"]+1.e-10)
                        self.assertLessEqual(z["abs_change_pp"]["estimate"],z["rms_change_pp"]["estimate"]+1.e-10)
                        self.assertAlmostEqual(delta,z["saving_change_ref_pp"]["estimate"]+
                                               z["denominator_change_pp"]["estimate"])
                for a,b in ((50,250),(250,500)):
                    key=f"{a}-{b}"
                    diff=difference[key]["net_change_pp"]["estimate"]
                    if diff is not None:
                        self.assertAlmostEqual(diff,task[left][key]["net_pp"]["estimate"]-
                                               task[right][key]["net_pp"]["estimate"])

    def test_the_original_event_was_not_overwritten(self):
        q=self.s["full"]["BW1"]
        self.assertEqual(q["stop100"]["numerical"]["estimate"],1/384)
        self.assertEqual(q["stop100"]["physical"]["estimate"],1/384)
        self.assertIsNone(q["stop100"]["gain_pct"]["estimate"])
        self.assertIsNotNone(q["stop100"]["short_gain_pct"]["estimate"])
        self.assertIsNone(w.case_map(self.s)["BW1",100,500]["cost"])
        self.assertIn(dict(dataset=42,training=103,index=23),self.s["excluded"])
        self.assertEqual(len([v for v in self.s["events"] if v["level"]=="BW1"]),1)

    def test_reported_failures_and_completion_constraints(self):
        failed={(k["level"],k["cut"]):k for k in self.s["fixed_prefix_bounds"]}
        self.assertEqual(set(failed),{("BW1",100),("CPU1",100),("CPU1",500)})
        self.assertEqual(failed["CPU1",500]["failed"],17)
        self.assertTrue(all(k["last_finite_checkpoints"]==[200] for k in failed.values()))
        cpu=self.s["full"]["CPU1"]
        self.assertIsNone(cpu["stop500"]["gain_pct"]["estimate"])
        self.assertIsNone(cpu["250-500"]["net_pp"]["estimate"])
        self.assertEqual(len(self.s["events"]),19)
        self.assertTrue(all(e["module"]==7 for e in self.s["events"]))
        self.assertEqual(self.s["complete"],365)

    def test_aggregate_tables_preserve_failure_denominators(self):
        import csv
        with (self.out/"per_seed.csv").open(encoding="utf-8",newline="") as stream:
            entries=list(csv.DictReader(stream))
        self.assertEqual(len(entries),216)
        for name in w.LEVELS:
            for c in w.CUTS:
                rows=[r for r in entries if r["level"]==name and int(r["cut"])==c]
                self.assertEqual(len(rows),6)
                q=self.s["full"][name][f"stop{c}"]
                for k in ("physical","numerical"):
                    self.assertAlmostEqual(sum(int(r[k]) for r in rows)/384,q[k]["estimate"])
                if any(int(r["invalid"]) for r in rows):
                    self.assertIsNone(q["gain_pct"]["estimate"])
                else:
                    self.assertAlmostEqual(np.mean([float(r["gain_pct"]) for r in rows]),q["gain_pct"]["estimate"])
