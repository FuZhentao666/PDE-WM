"""Verify Wave 10 ledgers, rebuild estimates from public inputs, or replay simulations.

Examples from the repository root
    python scripts/reproduce_wave10.py
    python scripts/reproduce_wave10.py --statistics --workers 8
    python scripts/reproduce_wave10.py --statistics --only phase replication
    python scripts/reproduce_wave10.py --simulate --run-root /scratch/run --cards 0 1 --workers 24

Without --simulate this never submits training or PDE control jobs. --partial is
only for reviewing a release in progress. It does not certify a final release.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import gzip
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("wave9", "failure", "theory", "poles", "decision", "planners", "work",
          "withdrawal", "withdrawal_refine", "transport", "external", "external_confirm",
          "phase", "return", "cg_blocks", "substeps", "flux", "development", "internal", "replication",
          "integration","crossflow","kernel","ridge","ks_histories","ks_actions","ks_blocks","ks_analytic","ks_block_branches","signed_replay","persistence","resolution","veto","shear","margin","charge","jets_precision","cg_veto","families","joint_family","all_families","overview","evidence")
CG = ("external", "external/candidate", "external_confirm")
PANEL = "by_seed.csv groups.csv effects.csv summary.json.gz"
ATOL, RTOL = 1.e-10, 2.e-8
NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def unique(pairs):
    d = dict(pairs)
    require(len(d) == len(pairs), "Duplicate JSON field")
    return d


def reject(token):
    raise ValueError("Nonfinite JSON literal "+token)


def real(token):
    number = float(token)
    require(math.isfinite(number), "JSON float out of range")
    return number


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8-sig") as f:
        return json.load(f, object_pairs_hook=unique, parse_constant=reject, parse_float=real)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for b in iter(lambda: src.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def check_cg(root):
    for rel in CG:
        folder = root/"wave10_archive"/rel
        files = read(folder/"manifest.json")["files"]
        expected = {"audit.json", "records.jsonl.gz", "seed_metrics.csv", "statistics.json", "summary.md"}
        if rel == "external":
            expected.add("horizon_diagnostics.json")
        if rel == "external_confirm":
            expected.update(("protocol.json", "preregistration.md"))
        require(files.keys() == expected, f"Missing external artifacts for {rel}")
        for name, h in files.items():
            require(digest(folder/name) == h, f"Changed {rel}/{name}")
    print("Verified three ControlGym file manifests.", flush=True)


def values(a, b, tag, *, csv_cell=False):
    if type(a) is type(b) and type(a) not in (dict, list) and a == b:
        return
    if type(a) is dict and type(b) is dict:
        if a.keys() != b.keys():
            raise ValueError(f"{tag} different fields {sorted(a.keys() ^ b.keys())[:5]}")
        for key in a:
            values(a[key], b[key], tag+"/"+key)
        return
    if type(a) is list and type(b) is list:
        require(len(a) == len(b), f"{tag} different lengths")
        for i, (x, y) in enumerate(zip(a, b)):
            values(x, y, tag+"/"+str(i))
        return
    if csv_cell and a.startswith("[") and b.startswith("["):
        # Several ledgers serialize numeric vectors into individual CSV cells.
        # Preserve the exact length, ordering, discrete types and labels.
        values(json.loads(a), json.loads(b), tag)
        return
    if csv_cell and NUMBER.fullmatch(a) and NUMBER.fullmatch(b):
        if any(k in a+b for k in ".Ee"):
            a, b = float(a), float(b)
    if type(a) is type(b) is float:
        if math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, abs_tol=ATOL, rel_tol=RTOL):
            return
    raise ValueError(f"{tag} published {str(a)[:100]!r} rebuilt {str(b)[:100]!r}")


# Generated single-precision checks on synthetic fields have separate platform
# references. Do not use this path for any statistic estimated on held-out data.
SYNTHETIC = {
    "theory":("605663d1c6e16865e5d594af187f115b251ff47dcde7194b5eb3a886564f00a0",
              "51a45561c8786f069ccad205d0d51dbc4a360633071f03f8e2e7dd4bfc9daba6"),
    "actuator":("c8101fd999179bde57667d92bac5b3d61f128831d409bfe91e3acebe337c38c8",
                "85f770ad24e294440fad2c5236cadded76c15e7850a93c09ce382a986014ce0a"),
    "geometry":("eab8105f9ee27be13de2e23a2bafb9e2b20ef5292916e16f6f2872591e19c0b5",
                "a1407d6d37462c126b247fc7aed5487e79cb7c87b8302f31be7223cfa88809c3"),
}


def published(root, relative):
    source = root/relative
    name = relative.parent.name
    if name not in SYNTHETIC or relative.parts!=("wave10_archive",name,"verification.json"):
        return source
    linux = root/"wave10_archive/runtime/linux"/name/"verification.json"
    for p,want in zip((source,linux),SYNTHETIC[name]):
        data = p.read_bytes().replace(b"\r\n",b"\n")
        require(hashlib.sha256(data).hexdigest()==want, f"Changed synthetic reference {p}")
    chosen = linux if sys.platform.startswith("linux") else source
    print("Synthetic reference",chosen.relative_to(root),flush=True)
    return chosen


def compare(reference, fresh):
    """Exact discrete outcomes and keys. Tolerance for comparisons of floating-point statistics only."""
    require(reference.is_file() and fresh.is_file(), f"Missing {reference} or its reconstruction")
    require(fresh.stat().st_size > 0, f"Empty reconstruction for {reference}")
    tag = str(reference)
    if fresh.suffix == ".png":
        with fresh.open("rb") as f:
            require(f.read(8) == b"\x89PNG\r\n\x1a\n", f"Bad image {tag}")
        return
    if fresh.suffix == ".svg":
        require(ET.parse(fresh).getroot().tag.endswith("}svg"), f"Bad SVG {tag}")
        return
    if fresh.suffix == ".csv":
        with reference.open(encoding="utf-8-sig", newline="") as x, fresh.open(encoding="utf-8-sig", newline="") as y:
            left, right = csv.reader(x), csv.reader(y)
            keys = next(left)
            require(next(right) == keys and len(set(keys)) == len(keys), f"{tag} column mismatch")
            for i, (a, b) in enumerate(zip_longest(left, right), 2):
                require(a is not None and b is not None and len(a) == len(b) == len(keys), f"{tag} row {i}")
                if a != b:
                    for k, value, rebuilt in zip(keys, a, b):
                        if value != rebuilt:
                            values(value, rebuilt, f"{tag} row {i} {k}", csv_cell=True)
        return
    if fresh.name.endswith((".json", ".json.gz")):
        a, b = read(reference), read(fresh)
        if fresh.name == "verification.json":
            for key in ("torch", "torch_version"):
                if key in a and key in b and a[key] != b[key]:
                    print("Runtime version changed", key, a.pop(key), "to", b.pop(key), flush=True)
        values(a, b, tag)
        return
    require(reference.read_text(encoding="utf-8-sig") == fresh.read_text(encoding="utf-8-sig"), tag+" differs")


def run(program, *argv):
    cmd = [sys.executable, str(ROOT/"scripts"/(program+".py")), *map(str, argv)]
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONUTF8="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", MPLBACKEND="Agg")
    print("\nRunning", program, *argv, flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT, env=env)


def paths(folder, names):
    return tuple(folder/p for p in names.split())


@dataclass
class Rebuild:
    source: Path
    tmp: Path
    workers: int
    partial: bool
    verified: int = 0

    def prepare(self):
        r = self.tmp/"results"
        r.mkdir()
        shutil.copyfile(self.source/"wave10_manifest.json", r/"wave10_manifest.json")
        reference = "wave9_statistical_audit.json"
        if (self.source/reference).is_file():
            shutil.copyfile(self.source/reference, r/reference)
        # Every command that may emit a file beside an input sees a private tree.
        shutil.copytree(self.source/"wave10_archive", r/"wave10_archive")
        (r/"wave10_figures").mkdir()
        return r

    def rebuild(self, files, program, *argv):
        out = self.tmp/"results"
        pairs = [(published(self.source,f.relative_to(out)), f) for f in files]
        # Removing the named scratch copies prevents an unchanged output from passing.
        for src, fresh in pairs:
            require(src.is_file() and fresh.resolve().is_relative_to(out.resolve()),
                    f"Missing published file or invalid destination {fresh}")
            fresh.unlink(missing_ok=True)
        run(program, *argv)
        for src, fresh in pairs:
            compare(src, fresh)
        self.verified += len(pairs)
        print("Rechecked", len(pairs), "products for", program, flush=True)

    def execute(self, selected):
        r = self.prepare()
        a, fig = r/"wave10_archive", r/"wave10_figures"
        extra = ("--workers", self.workers)
        base = ("--results", r)
        for suite in selected:
            d = a/suite
            script = "summarize_wave10_"+suite
            out = ("--out", d)
            if suite == "wave9":
                names = "wave9_corrected_analysis_report.md wave9_protocol_audit.md wave9_statistical_audit.json"
                self.rebuild(paths(r, names), "audit_wave9_corrected", "--out-dir", r)
            elif suite == "failure":
                self.rebuild((d/"summary.json", fig/"e4_examples.png", fig/"e4_survival.png"),
                             "build_wave10_failure", *base, "--docs", self.tmp/"docs")
                self.rebuild(paths(d, "growth_bounds.json growth_by_run.csv growth_paths.csv"),
                             "audit_wave10_enstrophy", *out, *base)
                self.rebuild(paths(d, "step_intervals.csv step_summary.csv corner_paths.csv corner_summary.csv"),
                             "summarize_wave10_step", *out)
                self.rebuild((fig/"step_intervention.png",), "plot_wave10_step", *base, "--out", fig)
            elif suite == "theory":
                self.rebuild(paths(d, "verification.json synthetic_checks.png"), "verify_wave10_theory",
                             "--output", d/"verification.json", "--figure", d/"synthetic_checks.png")
                self.rebuild((d/"threshold.json",), "verify_wave10_threshold", "--output", d/"threshold.json")
                self.rebuild((d/"stage_bound.json",fig/"stage_bound.png"), "check_wave10_stage_bound", *base)
                self.rebuild((d/"greedy.json",d/"greedy.csv",fig/"greedy.png"), "check_wave10_greedy", *base)
                self.rebuild((d/"horizons.csv",),"check_wave10_horizons",*base)
                self.rebuild((d/"ratio.json",d/"ratio.csv",fig/"ratio.png"),"check_wave10_ratio",*base)
                self.rebuild((d/"earlier.json",d/"earlier.csv",fig/"earlier.png",fig/"probe_choice.png"),"check_wave10_earlier",*base)
                self.rebuild((d/"margins.json",),"check_wave10_margins",*base)
                self.rebuild((d/"driven.json",d/"driven.csv"),"check_wave10_driven",*base)
                self.rebuild((d/"rollout.json",d/"rollout_windows.csv",d/"rollout_paths.csv",fig/"rollout.png"),
                             "check_wave10_rollout",*base)
                self.rebuild((d/"two_step.json",d/"two_step.csv",fig/"two_step.png"),"check_wave10_two_step",*base)
                self.rebuild((d/"expansion.json",d/"expansion.csv"),"check_wave10_expansion",*base)
                self.rebuild((d/"fixed_drive.json",d/"fixed_cases.csv",d/"fixed_paths.csv",fig/"fixed_drive.png"),
                             "check_wave10_contraction",*base)
                self.rebuild((d/"joint_bound.json",d/"joint_bound.csv",d/"joint_turns.csv",fig/"joint_bound.png"),
                             "check_wave10_joint",*base)
                self.rebuild((d/"critical.json",d/"critical.csv",d/"critical_direct.csv",
                              d/"critical_grouped.csv",fig/"critical_window.png"),
                             "check_wave10_critical",*base)
                self.rebuild((d/"window_bound.json",d/"window_bound.csv",fig/"window_bound.png"),
                             "check_wave10_windows",*base)
                self.rebuild((d/"flips.json",d/"flip_groups.csv",d/"flip_limit.csv",d/"flip_scaling.csv",
                              fig/"sign_aggregation.png"),"check_wave10_flips",*base)
                self.rebuild((d/"preview.json",d/"preview.csv",d/"preview_paths.csv",d/"preview_scaling.csv",
                              fig/"preview.png"),"check_wave10_preview",*base)
                self.rebuild((d/"transport.json",d/"transport.csv",fig/"transport_bound.png"),
                             "check_wave10_transport",*base)
                self.rebuild((d/"forced.json",d/"forced.csv",d/"forced_causal.csv",fig/"forced.png"), "check_wave10_forced", *base)
                for name, picture in (("actuator", "indistinguishable.png"), ("geometry", "geometry.png")):
                    self.rebuild(paths(a/name, "verification.json "+picture), "verify_wave10_"+name,
                                 "--out", a/name, "--figure")
            elif suite == "poles":
                self.rebuild(paths(d, "algebra.json poles.csv"), "verify_wave10_poles",
                             "--input", d/"coefficients.json", *out)
                run("export_wave10_poles", *out, "--verify")
                self.rebuild(paths(d, "development.csv contrasts.csv timing.csv validation.json"),
                             script, "--root", d)
                self.rebuild((fig/"feedback_development.png",), "plot_wave10_feedback", *base, "--out", fig)
            elif suite == "decision":
                run(script, *out, "--verify")
            elif suite == "planners":
                run(script, *base, *out, "--verify")
                self.rebuild(paths(d, "arms.csv jobs.csv prefixes.csv budget_paths.csv pairs.csv interactions.csv "
                                     "mechanism_runs.csv budgets.svg mechanisms.svg screens.md"), script, *base, *out)
                run(script, *base, *out, "--verify")
            elif suite in ("work", "withdrawal", "withdrawal_refine", "transport"):
                names = {
                    "work": "intervals.csv per_seed.csv summary.json turb_contrast.csv turb.png",
                    "withdrawal": "finite_pairs.csv intervals.csv per_seed.csv provenance.csv summary.json withdrawal.png",
                    "withdrawal_refine": "budget.csv events.csv finite_pairs.csv focus.csv intervals.csv "
                                         "per_seed.csv provenance.csv summary.json withdrawal_refine.png",
                    "transport": "arms.csv by_dataset.csv diagnostics.csv effects.csv factorial.csv hardware_pairs.csv "
                                 "summary.json.gz timeline.csv timeline_effects.csv timing.png transport.png",
                }[suite]
                work = ("--work", a/"work/summary.json") if suite == "withdrawal" else ()
                self.rebuild(paths(d, names), script, *base, *out, *work)
            elif suite in ("external", "external_confirm"):
                for sub in ([d, d/"candidate"] if suite == "external" else [d]):
                    params = ("--candidate",) if sub != d else ()
                    files = read(sub/"manifest.json")["files"]
                    generated = tuple(sub/k for k in files if k != "records.jsonl.gz")
                    self.rebuild(generated, script, "--archive", sub/"records.jsonl.gz", *out, *params)
                check_cg(r)
                if suite == "external_confirm":
                    self.rebuild((fig/"external_confirm.png",), "plot_wave10_external", *base, "--out", fig)
            elif suite == "cg_blocks":
                names = "policy_blocks.csv paired_blocks.csv policy.csv paired.csv events.csv sign_tests.csv summary.json.gz"
                self.rebuild(paths(d, names), script, *out)
                run("check_wave10_cg_signs", *out)
                self.rebuild((fig/"cg_blocks.png",), "plot_wave10_cg_blocks", *base, "--out", fig)
            elif suite == "phase":
                law = a/"phase_law"
                self.rebuild(paths(law,"lag.csv verification.json"), "verify_wave10_phase_law",
                             "--data",law,"--out",law)
                self.rebuild(paths(law,"frozen.csv frozen.json"), "verify_wave10_frozen_phase",
                             "--data",law,"--out",law)
                self.rebuild(paths(law,"stokes.csv stokes.json"), "verify_wave10_stokes",
                             "--data",law,"--out",law)
                final = read(d/"manifest.json")["jobs"] == 236
                require(final or self.partial, "Incomplete phase evaluation")
                prefixes = ["development"] + (["independent"] if final else [])
                names = [f"{s}_{k}{b}.csv" for s in prefixes for k in ("policy", "paired") for b in ("", "_blocks")]
                names += ["bridge.csv", "validation.json"]
                if final:
                    names += ["batch_events.csv", "sign_tests.csv", "event_margins.csv"]
                self.rebuild(tuple(d/f for f in names), script, "--root", d,
                             *([] if final else ["--development-only"]))
                if final:
                    run("check_wave10_phase_signs", *base)
                    self.rebuild((fig/"phase_independent.png",fig/"phase_effort.png"), "plot_wave10_phase_results", *base, "--out", fig)
                    signed = a/"signed_costs"
                    self.rebuild(paths(signed,"blocks.csv summary.csv joint_blocks.csv joint.csv validation.json"),
                                 "audit_wave10_signed_costs",*base,"--out",signed)
                    self.rebuild((fig/"signed_costs.png",), "plot_wave10_signed_costs", *base, "--out", fig)
                replay = a/"phase_replay"
                self.rebuild(paths(replay,"by_block.csv summary.csv validation.json"),
                             "decompose_wave10_phase","--out",replay,"--phase",d,"--law",law,
                             *([] if final else ["--development-only"]))
                self.rebuild((fig/"phase_development.png",), "plot_wave10_phase", *base, "--out", fig)
            elif suite == "crossflow":
                final = read(d/"manifest.json")["jobs"]==136
                require(final or self.partial,"Incomplete replay")
                self.rebuild(paths(d,"paired.csv paired_blocks.csv policy.csv policy_blocks.csv validation.json"),
                             script,*out,"--phase",a/"phase","--replay",a/"phase_replay",
                             *([] if final else ["--development-only"]))
                self.rebuild((fig/"command_development.png",), "plot_wave10_crossflow", *base, "--out", fig)
                if final:
                    self.rebuild((fig/"command_independent.png",), "plot_wave10_crossflow", *base, "--out", fig, "--independent")
            elif suite == "kernel":
                self.rebuild(paths(d, "arms.csv pairs.csv by_seed.csv response.csv validation.json"), script,
                             *base, "--folder", d, *out)
                self.rebuild((fig/"ks_complement.png",), "plot_wave10_ks", *base, "--only", "kernel", "--out", fig)
            elif suite == "ks_histories":
                self.rebuild(paths(d, "by_seed.csv groups.csv validation.json"), "audit_wave10_ks_histories",
                             "--folder", d, "--kernel", a/"kernel", *out)
                self.rebuild((fig/"ks_histories.png",), "plot_wave10_ks_histories", *base, "--out", fig)
            elif suite == "ks_actions":
                self.rebuild(paths(d, "by_seed.csv groups.csv validation.json"), "audit_wave10_ks_actions",
                             "--folder", d, "--kernel", a/"kernel", "--refs", a/"ks_histories", *out)
                self.rebuild((fig/"ks_actions.png",), "plot_wave10_ks_actions", *base, "--out", fig)
            elif suite == "ridge":
                self.rebuild(paths(d, "arms.csv pairs.csv by_seed.csv sensitivity.csv validation.json"), script,
                             *base, "--kernel", a/"kernel", "--folder", d, *out)
                self.rebuild((fig/"ks_regularization.png",), "plot_wave10_ks", *base, "--only", "ridge", "--out", fig)
            elif suite == "return":
                final = read(d/"manifest.json")["jobs"] == 392
                require(final or self.partial, "Incomplete return path evaluation")
                names = "by_block.csv paired_by_block.csv poles.csv validation.csv groups.csv effects.csv summary.json.gz"
                if final:
                    names += " events.csv tests.csv"
                self.rebuild(paths(d, names), script, *out, *(["--final"] if final else []))
                run("check_wave10_return_signs", *out, *([] if final else ["--pilot"]))
                if final:
                    self.rebuild((fig/"return_events.png",fig/"return_utility.png"),
                                 "plot_wave10_return",*base,"--out",fig)
            elif suite in ("substeps", "flux"):
                files = ("diagnostics.csv sensitivity.csv paths.csv" if suite == "substeps" else
                         "risks.csv terms.csv ceiling.csv windows.csv path_contributions.csv")
                self.rebuild(paths(d, PANEL+" by_run.csv "+files), script, *out, *base, *extra)
                if suite == "substeps":
                    self.rebuild((fig/"substep_arithmetic.png",),"plot_wave10_substeps",*base,"--out",fig)
                else:
                    self.rebuild((d/"work_signs.csv",fig/"flux_signs.png"),"audit_wave10_flux_signs",
                                 *base,*out,"--figures",fig)
            elif suite == "development":
                self.rebuild(paths(d, PANEL+" power.csv"), "summarize_wave10_groups", *base, *out, *extra)
                mde = a/"planning/observer_mde.csv"
                self.rebuild((mde,), "plan_wave10_power", "--input", d/"power.csv", "--output", mde)
            elif suite == "internal":
                self.rebuild(paths(d, PANEL+" primary.csv by_dataset.csv withdrawal.csv withdrawal_per_seed.csv"),
                             script, *base, *out, *extra)
            elif suite == "replication":
                self.rebuild(paths(d, "batch_events.csv sign_tests.csv per_arm.csv audit.json.gz policy_blocks.csv "
                                     "policy_effects.csv comparison_blocks.csv comparison_effects.csv "
                                     "withdrawal_blocks.csv withdrawal_effects.csv event_effects.csv"), script, *base, *out)
                self.rebuild((d/"independent_checks.json",), "check_wave10_signs", *base)
            elif suite == "ks_analytic":
                final = read(d/"manifest.json")["jobs"]==34
                require(final or self.partial, "Independent analytic panels incomplete")
                files = "policy_blocks.csv policy.csv paired_blocks.csv paired.csv density_blocks.csv density.csv "
                files += "by_fit.csv windows.csv windows_blocks.csv validation.json"
                self.rebuild(paths(d,files),script,*base,"--folder",d,*out,*([] if final else ["--development-only"]))
                names = ["ks_analytic_development.png"] + (["ks_analytic_independent.png"] if final else [])
                self.rebuild(tuple(fig/x for x in names),"plot_wave10_ks_analytic",*base,"--out",fig,
                             *([] if final else ["--development-only"]))
            elif suite == "ks_blocks":
                files = "policy_blocks.csv policy.csv paired_blocks.csv paired.csv fits_blocks.csv fits.csv "
                files += "response_blocks.csv response.csv directional_blocks.csv directional.csv "
                files += "first_alarm.csv events.csv sign_tests.csv summary.json.gz"
                self.rebuild(paths(d, files), script, "--folder", d, *out)
                run("check_wave10_ks_signs", *out)
            elif suite == "ks_block_branches":
                files = "histories_blocks.csv histories.csv actions_blocks.csv actions.csv validation.json"
                self.rebuild(paths(d,files),"audit_wave10_ks_block_branches","--upstream",a/"ks_blocks",*out)
                self.rebuild((fig/"ks_branches_3.png",fig/"ks_branches_4.png"),"plot_wave10_ks_actions",
                             *base,"--out",fig,"--independent")
            elif suite == "signed_replay":
                names = [k+ext+".csv" for k in ("policy","paired","overlap","mechanism") for ext in ("","_blocks")]
                names += ["events.csv","sign_tests.csv","validation.json"]
                self.rebuild(tuple(d/name for name in names),script,*out)
                run("check_wave10_signed_replay",*out)
                self.rebuild((fig/"signed_replay.png",),"plot_wave10_signed_replay",*base,"--out",fig)
            elif suite == "persistence":
                names = [k+ext+".csv" for k in ("policy","paired","intervention") for ext in ("","_blocks")]
                names += ["first_counts.csv","validation.json"]
                self.rebuild(tuple(d/name for name in names),script,*out)
                self.rebuild((fig/"persistence.png",),"plot_wave10_persistence",*base,"--out",fig)
            elif suite == "resolution":
                names = [k+ext+".csv" for k in ("policy","signed","agreement","changes") for ext in ("","_blocks")]
                names += ["projection.csv","validation.json"]
                self.rebuild(tuple(d/name for name in names),script,*out)
                self.rebuild((fig/"resolution.png",),"plot_wave10_resolution",*base,"--out",fig)
            elif suite == "jets_precision":
                files = "first.csv counts.csv risk_blocks.csv policy.csv policy_blocks.csv paired.csv paired_blocks.csv validation.json"
                self.rebuild(paths(d, files), "summarize_wave10_precision", *out)
                self.rebuild((fig/"jets_precision.png",), "plot_wave10_precision", *base, "--out", fig)
                if (a/"rehearsal/assignment.json").is_file():
                    self.rebuild((a/"rehearsal/comparison.csv",),"check_wave10_rehearsal","--archive",a)
                if (a/"panel_width/manifest.json").is_file():
                    panel = a/"panel_width"
                    files = "risk_blocks.csv risk.csv trace.csv timing.csv prefix.csv validation.json"
                    self.rebuild(paths(panel,files),"summarize_wave10_width","--out",panel)
            elif suite == "cg_veto":
                names = "links.csv blocks.csv policies.csv checks.csv failures.csv matching.csv validation.json"
                self.rebuild(paths(d,names),script,*out)
                self.rebuild((fig/"cg_veto.png",),"plot_wave10_native",*base,"--out",fig)
            elif suite == "charge":
                names = [k+ext+".csv" for k in ("policy", "preview", "paired", "agreement")
                         for ext in ("", "_blocks")]
                self.rebuild(tuple(d/name for name in [*names, "matching.csv", "validation.json"]), script, *out)
                self.rebuild((fig/"charge.png",), "plot_wave10_charge", *base, "--out", fig)
            elif suite == "margin":
                names = [k+ext+".csv" for k in ("policy","stage","future","paired","agreement","solver")
                         for ext in ("","_blocks")]
                self.rebuild(tuple(d/name for name in [*names,"validation.json"]),script,*out)
                extra=[k+ext+".csv" for k in ("windows","window_joint","window_pair") for ext in ("","_blocks")]
                self.rebuild(tuple(d/name for name in [*extra,"window_validation.json"]),"summarize_wave10_windows",*out)
                self.rebuild((fig/"margin.png",),"plot_wave10_margin",*base,"--out",fig)
                if (a/"separation/manifest.json").is_file():
                    self.rebuild(paths(a/"separation","blocks.csv paired.csv counts.csv timing.csv order_blocks.csv validation.json"),
                                 "summarize_wave10_separation","--out",a/"separation")
                    self.rebuild((fig/"separation.png",),"plot_wave10_separation",*base,"--out",fig)
            elif suite == "shear":
                self.rebuild(paths(d,"policy.csv paired.csv audits.csv validation.json"),script,*out)
                self.rebuild((d/"orientation.csv",),"check_wave10_rotation",*out)
                self.rebuild((fig/"shear.png",),"plot_wave10_shear",*base,"--out",fig)
            elif suite == "veto":
                names = [k+ext+".csv" for k in ("policy","stage","paired","withdrawal","work","order","witness","agreement","solver")
                         for ext in ("","_blocks")]
                names += ["first_counts.csv","validation.json"]
                self.rebuild(tuple(d/name for name in names),script,*out)
                self.rebuild((fig/"veto.png",),"plot_wave10_veto",*base,"--out",fig)
                if (a/"crossing/manifest.json").is_file():
                    self.rebuild(paths(a/"crossing","checks.csv interventions.csv summary.json"),
                                 "summarize_wave10_crossing","--input",a/"crossing",
                                 "--parents",d,"--out",a/"crossing")
                    self.rebuild(paths(a/"crossing","truth.csv patterns.csv amplitudes.csv"),
                                 "summarize_wave10_switches","--input",a/"crossing","--parents",d)
                    self.rebuild((fig/"crossing.png",), "plot_wave10_crossing", *base, "--out", fig)
                    self.rebuild((fig/"drive_switches.png",), "plot_wave10_switches", *base, "--out", fig)
            elif suite == "all_families":
                self.rebuild(paths(d,"sensitivity.csv audit.json"),"check_wave10_joint_family",*base,*out,"--with-signed")
                self.rebuild(paths(d,"vote_changes.csv shared_failures.csv"),"check_wave10_multiplicity",*base,*out)
            elif suite == "joint_family":
                self.rebuild(paths(d,"sensitivity.csv audit.json"),"check_wave10_joint_family",*base,*out)
            elif suite == "families":
                self.rebuild(paths(d,"sensitivity.csv audit.json"),"check_wave10_families",*base,*out)
            elif suite == "evidence":
                streams = a/"streams"
                if (streams/"streams.json").is_file():
                    self.rebuild(paths(streams,"generator_ranges.csv generator_repaired.csv epoch_overlaps.csv exposed_votes.csv streams.json"),
                                 "check_wave10_streams",*base,"--out",streams)
                dev = a/"dev_streams"
                if (dev/"rerun.json.gz").is_file():
                    self.rebuild(paths(dev,"summary.json endpoints.csv changes.csv first_events.csv discordance.csv ledger.csv"),
                                 "summarize_wave10_dev_streams",*base,"--out",dev)
                    self.rebuild((fig/"dev_streams.png",),"plot_wave10_dev_streams",*base,"--out",fig)
                epochs = a/"cg_epochs"
                if (epochs/"rerun.json.gz").is_file():
                    self.rebuild(paths(epochs,"summary.json events.csv decisions.csv paired.csv by_block.csv validation.csv ledger.csv"),
                                 "summarize_wave10_cg_epochs",*base,"--out",epochs)
                    self.rebuild((fig/"cg_epochs.png",),"plot_wave10_cg_epochs",*base,"--out",fig)
                host = a/"host_feedback"
                if (host/"feedback.json.gz").is_file():
                    self.rebuild(paths(host,"audit.json blocks.csv arm_blocks.csv paired.csv alarms.csv"),
                                 "summarize_wave10_host",*base,"--out",host)
                field = a/"field_case"
                if (field/"manifest.json").is_file():
                    self.rebuild(paths(field,"endpoints.csv validation.json"),"summarize_wave10_field_case",
                                 "--out",field)
                pair = a/"feedback_pair"
                if (pair/"pairs.json.gz").is_file():
                    self.rebuild(paths(pair,"audit.json by_seed.csv endpoints.csv discordance.csv differences.csv actions.csv transitions.csv"),
                                 "summarize_wave10_feedback_pair",*base,"--out",pair)
                act = a/"actuation"
                if (act/"replay.json.gz").is_file():
                    self.rebuild(paths(act,"audit.json plant.csv commands.csv"),
                                 "summarize_wave10_actuation",*base,"--out",act)
                    if (act/"masks").is_dir():
                        self.rebuild(paths(act,"platform.json platform.csv differences.csv"),
                                     "summarize_wave10_platform",*base,"--out",act)
                self.rebuild((d/"input_digests.csv",),"build_wave10_input_packet",*base,*out,
                             "--verify",d/"input_replay.json")
                self.rebuild(paths(d,"legacy.csv e9.csv frozen.csv external.csv"),
                             "build_wave10_evidence",*base,*out)
                self.rebuild((d/"block_risk.csv",),"check_wave10_block_risk",*base,*out)
                self.rebuild((d/"risk_design.json",),"check_wave10_risk_design",*out)
                self.rebuild(paths(d,"completion.csv prefixes.csv completion_pairs.csv"),"check_wave10_completion",*base,*out)
                self.rebuild(paths(d,"majority_blocks.csv majority_size.csv majority_margins.csv"),
                             "check_wave10_majority",*base,*out)
                self.rebuild(paths(d,"weights.csv weight_blocks.csv"),"check_wave10_weights",*base,*out)
                self.rebuild((fig/"majority.png",),"plot_wave10_majority",*base,"--out",fig)
                self.rebuild(paths(d,"teacher_counts.csv primary_fits.csv"),
                             "check_wave10_training",*base,*out)
            elif suite == "overview":
                self.rebuild((d/"primary.csv",d/"by_seed.csv",fig/"confirmation.png"),
                             "plot_wave10_confirmation",*base,*out,"--figures",fig)
            elif suite == "integration":
                self.rebuild(paths(d, "exposure.csv replication_sensitivity.csv events.csv"),
                             "audit_wave10_long_traces", *out, *base)
            else:
                raise ValueError(suite)


def suites(root, partial, only):
    if only:
        return tuple(s for s in SUITES if s in only)
    if not partial:
        return SUITES
    a = root/"wave10_archive"
    deferred = {"internal", "replication", "integration", "substeps", "flux", "cg_blocks", "crossflow", "kernel", "ridge", "ks_histories", "ks_actions", "ks_blocks", "ks_analytic", "ks_block_branches", "signed_replay", "persistence", "resolution", "veto", "shear", "margin", "charge", "jets_precision", "cg_veto", "families", "joint_family", "all_families", "overview"}
    return tuple(s for s in SUITES if s not in deferred or
                 ((a/s/"manifest.json").is_file() if s in ("charge","jets_precision","cg_veto") else (a/s).is_dir()))


def audit(root, tmp, partial):
    run("index_wave10_release", "--results", root, *(["--partial"] if partial else []))
    run("index_wave10_technical", "--results", root, *(["--partial"] if partial else []))
    check_cg(root)
    a = root/"wave10_archive"
    if not partial or (a/"replication/independent_checks.json").is_file():
        run("check_wave10_certificates", "--results", root, "--with-generators", "--out", tmp/"receipts")
        compare(a/"planning/cfs_checks.csv", tmp/"receipts/cfs_checks.csv")
        run("check_wave10_signs", "--results", root, "--out", tmp/"independent_checks.json")
        compare(a/"replication/independent_checks.json", tmp/"independent_checks.json")
    if not partial or read(a/"phase/manifest.json")["jobs"] == 236:
        run("check_wave10_phase_signs", "--results", root)
    if not partial or (a/"cg_blocks/manifest.json").is_file():
        run("check_wave10_cg_signs", "--out", a/"cg_blocks")
    if not partial or (a/"ks_blocks/manifest.json").is_file():
        run("check_wave10_ks_signs", "--out", a/"ks_blocks")
    if not partial or (a/"signed_replay/manifest.json").is_file():
        run("check_wave10_signed_replay","--out",a/"signed_replay")
    if not partial or (a/"persistence/manifest.json").is_file():
        run("export_wave10_persistence","--out",a/"persistence","--verify")
    if not partial or (a/"resolution/manifest.json").is_file():
        run("export_wave10_resolution","--out",a/"resolution","--verify")
    if not partial or (a/"shear/manifest.json").is_file():
        run("export_wave10_shear","--out",a/"shear","--verify")
    if not partial or (a/"veto/manifest.json").is_file():
        run("export_wave10_veto","--out",a/"veto","--verify")
    if not partial or (a/"margin/manifest.json").is_file():
        run("export_wave10_margin","--out",a/"margin","--verify")
    if not partial or (a/"charge/manifest.json").is_file():
        run("export_wave10_charge","--out",a/"charge","--verify")
    if not partial or (a/"cg_veto/manifest.json").is_file():
        run("export_wave10_cg_veto","--out",a/"cg_veto","--check")
    if not partial or (a/"jets_precision/manifest.json").is_file():
        run("export_wave10_precision","--out",a/"jets_precision","--verify")
        run("check_wave10_refit_inputs","--archive",a)
    pilot = partial and read(a/"return/manifest.json")["jobs"] == 8
    run("check_wave10_return_signs", "--out", a/"return", *(["--pilot"] if pilot else []))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT/"results")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--statistics", action="store_true", help="Rebuild and compare derived statistics")
    modes.add_argument("--simulate", action="store_true", help="Run every historical and locked simulation on Linux")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--only", choices=SUITES, nargs="+", help="Restrict --statistics to named suites")
    p.add_argument("--partial", action="store_true", help="Permit pending studies during development")
    p.add_argument("--run-root", type=Path, help="Separate Linux scratch area for --simulate")
    p.add_argument("--cards", type=int, nargs="+")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    if args.workers < 1 or (args.only and not args.statistics):
        p.error("Use positive workers and request --statistics when choosing suites")
    if not args.simulate and (args.cards or args.run_root or args.resume):
        p.error("--cards, --run-root and --resume require --simulate")
    root = args.results.resolve()
    if args.simulate:
        if args.partial or not args.run_root or not args.cards or min(args.cards) < 0 or len(set(args.cards)) != len(args.cards):
            p.error("Full simulation requires a separate run root, a final archive and distinct nonnegative card IDs")
        run("replay_wave10_supplements", "--results", root, "--with-core", "--with-veto", "--with-shear", "--with-margin", "--with-charge", "--with-precision", "--with-native", "--execute",
            "--run-root", args.run_root.resolve(), "--slots", args.workers, "--cards", *args.cards,
            *(["--resume"] if args.resume else []))
        return
    start = time.monotonic()
    with TemporaryDirectory(prefix="wave10-") as temp:
        tmp = Path(temp)
        audit(root, tmp, args.partial)
        n = 0
        if args.statistics:
            todo = suites(root, args.partial, args.only)
            check = Rebuild(root, tmp, args.workers, args.partial)
            check.execute(todo)
            n = check.verified
            print("Rebuilt", n, "products plus suite-specific audits across", " ".join(todo))
    print("Partial review" if args.partial else "Release verification", "passed in",
          round(time.monotonic()-start, 1), "seconds.")


if __name__ == "__main__":
    main()
