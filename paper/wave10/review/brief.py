"""Make a short reading guide exclusively from the current run's checked tables."""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal, ROUND_CEILING
import json
import math
from pathlib import Path


TASKS = {"ks": "KS", "jets": "Jets", "turb": "Turb"}
REFERENCES = {"zero": "Zero", "state": "S", "direct": "D", "fir": "FIR"}


def rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def select(records, **fields):
    matches = [r for r in records if all(r[k] == v for k, v in fields.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {fields}, got {len(matches)}")
    return matches[0]


def interval(r, names=("mean", "ci_low", "ci_high"), factor=1., digits=3):
    values = [float(r[k])*factor if r[k] else math.nan for k in names]
    if not any(map(math.isfinite, values)):
        return "unavailable"
    if not all(map(math.isfinite, values)):
        raise ValueError("Incomplete interval")
    x, a, b = (f"{v:.{digits}f}" for v in values)
    return f"{x} [{a}, {b}]"


def count(value, denominator):
    x = float(value)*denominator
    if not 0 <= x <= denominator or abs(round(x)-x) > 1.e-7:
        raise ValueError("Inconsistent event rate or denominator")
    return round(x)


def line(fields):
    return "| "+" | ".join(map(str, fields))+" |"


def primary(out):
    records = rows(out/"primary/primary.csv")
    if len(records) != 12:
        raise ValueError("Expected all twelve comparisons")
    yield "## What does changing the learning objective buy?"
    yield ""
    yield ("C emphasizes action coordinates. Only C versus the state observer S isolates "
           "the loss. D predicts the action target directly. FIR uses a linear history.")
    yield ""
    yield ("Each entry gives **C minus reference** in gain points, a widened 95% descriptive "
           "interval and **wins in 32 new blocks**. Higher gain is better. The original family "
           "requires at least 26 wins. A win needs a positive mean and a whole batch free of "
           "invalid results and monitored alarms, including the zero reference.")
    yield ""
    yield line(["Reference", *TASKS.values()])
    yield line(["---"]*4)
    for ref, label in REFERENCES.items():
        cells = [label]
        for env in TASKS:
            r = select(records, env=env, reference=ref)
            iv = interval(r, ("delta_gain_pp", "adjusted_lo", "adjusted_hi"))
            if (iv == "unavailable") != bool(int(r["invalid_pairs"])):
                raise ValueError("The mean and invalid counts disagree")
            if not 0 <= int(r["wins"]) <= 32-int(r["failed_blocks"]) <= 32:
                raise ValueError("Invalid whole-block tally")
            cells.append(f'{iv} · **{r["wins"]}/32**')
        yield line(cells)
    yield ""
    yield ("[Magnitude and frequency](primary/primary.csv) use distinct samples. Five "
           "datasets with 1,280 starts per task give the estimates. The separate wins "
           "use 256 starts per block. [Failure counts and tails](primary/risk.csv) "
           "include the raw number of evaluated paths and the number of distinct starts.")


def completion(out):
    tab = rows(out/"completion_pairs.csv")
    missing = rows(out/"completion.csv")
    limits, invalid = [], []
    for k in ("cross", "block"):
        status = select(missing, split=k, env="turb", arm="contrast")
        invalid.append(f'{int(status["missing"]):,}/{int(status["cells"]):,}')
        r = select(tab, split=k, env="turb", arm="contrast", other="zero")
        hi = Decimal(r["sup_hi"]).quantize(Decimal("0.01"), rounding=ROUND_CEILING)
        limits.append(f"{hi}%")
    yield (f"Turb C had {invalid[0]} unavailable gains in the crossed sample and {invalid[1]} "
           "in new blocks. With all other costs fixed, the [optimistic upper bounds]"
           f"(completion_pairs.csv) on C against zero are {limits[0]} and {limits[1]}, "
           "respectively. These are bounds on the records, with no sampling allowance.")


def withdrawals(out):
    paths = rows(out/"paths/paths.csv")
    counts = [f'{label} {select(paths, endpoint="cut_"+env+"_majority")["wins"]}/32'
              for env, label in TASKS.items()]
    yield "## When does an immediate saving coexist with a long loss?"
    yield ""
    yield ("[Withdrawal study](paths/paths.csv) — blocks in which a strict majority of "
           "starts saved in the sum of same-state comparisons but lost over the whole "
           "trajectory. Individual decisions could still cost more. **"+", ".join(counts)+"**.")


def veto(out):
    tab = [r for r in rows(out/"interventions/recomputed.csv")
           if r["study"] == "veto" and r["horizon"] == "500" and not r["other"]]
    yield ("[Simulator veto](interventions/recomputed.csv) — the solver now rejects each "
           "proposal unless it saves immediately. A reversal requires positive summed "
           "savings and a long loss on the same start on all three schemes. Counts include "
           "all 2,048 starts per task. Mean gains below are for the finest scheme only.")
    yield ""
    yield line(["Proposal", "Jets reversals", "Jets gain (%)", "Turb reversals", "Turb gain (%)"])
    yield line(["---"]*5)
    for arm, label in (("contrast","C"), ("state","S"), ("direct","D"),
                       ("fir","FIR"), ("oracle","True field")):
        cells = [label]
        for env in ("jets","turb"):
            use = [r for r in tab if r["env"] == env and r["arm"] == arm+"_veto"]
            event = select(use, table="agreement", scheme="", metric="strict_rate")
            n = count(event["mean"], 2048)
            if 32*float(select(use, table="agreement", scheme="", metric="strict_count")["mean"]) != n:
                raise ValueError("Matching reversal counts disagree")
            gain = select(use, table="policy", scheme="fine", metric="gain")
            cells.extend([str(n), interval(gain, digits=2)])
        yield line(cells)
    yield ""
    yield ("Intervals resample the 32 frozen fit blocks. All vetoes require the true "
           "current drive. The true-field proposal also replaces the estimated state.")


def charges(out):
    tab = [r for r in rows(out/"charges/recomputed.csv") if r["table"] == "agreement"
           and r["horizon"] == "500" and not r["scheme"] and not r["other"]]
    yield ("[Longer checks](charges/recomputed.csv) — fresh starts, 512 per task. "
           "Each cell counts reversals on all three schemes. Every accepted pulse "
           "had to pass each cumulative prefix. The separate rule also checked each "
           "charge. Both use future forcing and zero commands in the continuation.")
    yield ""
    yield line(["Task and proposal", "Sum 2", "Separate 2", "Sum 4", "Separate 4"])
    yield line(["---"]*5)
    for env in ("jets","turb"):
        for proposal, label in (("contrast","C"), ("oracle","true field")):
            cells = [TASKS[env]+" "+label]
            for rule in ("sum2","each2","sum4","each4"):
                arm = proposal+"_"+rule
                total = count(select(tab, arm=arm, env=env, metric="reversal")["mean"], 512)
                strong = count(select(tab, arm=arm, env=env, metric="separate")["mean"], 512)
                if strong > total or (rule.startswith("each") and strong != total):
                    raise ValueError("Reversals fail the policy's own constraints")
                cells.append(total)
            yield line(cells)


def replay(out):
    def relevant(name):
        return [r for r in rows(out/"replay"/(name+".csv"))
                if r["environment"]=="turb" and r["scope"]=="all" and r["horizon"]=="500"]
    endpoints=relevant("endpoints")
    effects=relevant("differences")
    yield "## Do the alarms and losses move together?"
    yield ""
    yield ("On Turb, the CPU either executes the stored accelerator sequence or recomputes "
           "each command from its own observations. Both use the same untreated CPU paths. "
           "At 500 decisions an adverse outcome includes a negative or undefined gain. "
           "The last column gives the paired change in percentage points with a pointwise "
           "95% interval. The 1,280 starts each have eight labels for C, S and D, one for FIR.")
    yield ""
    yield line(["Arm","Fixed alarms","Online alarms","Fixed adverse","Online adverse","Adverse rate change"])
    yield line(["---"]*6)
    for arm,name in (("contrast","C"),("state","S"),("direct","D"),("fir","FIR")):
        pair=[select(endpoints,arm=arm,mode=m) for m in ("fixed","online")]
        n=1280 if arm=="fir" else 10240
        cells=[name]
        for key in ("physical","adverse"):
            counts=[count(v[key],n) for v in pair]
            diff=select(effects,arm=arm,reference="fixed",metric=key)
            if (any(int(v["paths"])!=n or int(v[key+"_count"])!=a for v,a in zip(pair,counts))
                    or int(diff["paths"])!=n or int(diff["undefined"])!=0
                    or not math.isclose(float(diff["delta"]),(counts[1]-counts[0])/n,abs_tol=1.e-12)):
                raise ValueError("Inconsistent paired replay rates")
            cells.extend(f"{x:,}" for x in counts)
        cells.append(interval(diff,("delta","low","high"),100))
        yield line(cells)
    yield ""
    yield ("[Transitions](replay/transitions.csv) split each pair by the two observed alarms "
           "after the totals were known. [Full estimates](replay/differences.csv) retain "
           "missing means. Fixed commands depend on another trajectory's observations.")


def refits(out):
    risk = json.loads((out/"refits/risk.json").read_bytes())
    r = risk["precision"]
    all_arms = select(risk["counts"], arm="union", horizon=500)
    if (all_arms["failure"], all_arms["starts"], all_arms["blocks"]) != (
            r["failures"], r["starts"], r["blocks"]):
        raise ValueError("Risk denominators disagree")
    tab = [v for v in rows(out/"refits/recomputed.csv") if v["table"] == "paired"
           and v["horizon"] == "500" and v["left"] == "contrast" and v["right"] == "direct"]
    gain, tail, paired = (interval(select(tab, metric=k)) for k in
                          ("gain_pp", "cvar10_change", "cvar10_delta"))
    yield "## How rare were recorded failures after new fits?"
    yield ""
    yield (f'On multi-jump Jets, **{r["failures"]:,}/{r["starts"]:,}** starts had at least '
           f'one failure among five policies. Assuming independence across the {r["blocks"]} blocks, the '
           f'[one-sided 95% upper limit](refits/risk.json) is **{100*r["upper95"]:.3f}%** '
           "per start on this numerical grid. A finite loss can still occur. See the "
           "[sensitivity check](logs/refits.txt) for dependence between blocks.")
    yield ""
    yield (f'[C minus D](refits/recomputed.csv), in gain points, was **{gain}**. '
           f'The difference of their separate lower-tenth means was {tail}. '
           f'The lower-tenth mean of their paired differences was {paired}. '
           'These descriptive intervals answer different questions.')


def native(out):
    tab = [r for r in rows(out/"native/checks.csv") if r["horizon"]=="100"]
    pairs = rows(out/"native/links.csv")
    if len(tab)!=36 or len(pairs)!=2 or {r["precision"] for r in pairs}!={"f32"}:
        raise ValueError("External roster or collision count changed")
    yield "## Can the same local comparison lose elsewhere?"
    yield ""
    yield ("At 100 decisions each [external check](native/checks.csv) uses its own clock. "
           "The project rule pays for the successor. Native reward charges the current field. "
           "The native rule also compares the next field until the last command, which is zero. "
           "Each entry gives reversals among 8,192 starts, followed in parentheses by the number "
           "without a policy or reference alarm.")
    yield ""
    yield line(["Task","Rule","C","S","D","FIR","Linear","Field"])
    yield line(["---"]*8)
    for env,label in (("cg_burgers","Burgers"),("cg_ac","Allen–Cahn"),("cg_ks","KS")):
        for rule in ("project","native"):
            cells = [label,rule]
            for policy in ("contrast","state","direct","fir","adaptive_linear","field"):
                r = select(tab, task=env, rule=rule, objective=rule, proposal=policy)
                total,clean = int(r["reversals"]),int(r["clean_reversals"])
                if int(r["starts"])!=8192 or int(r["violations"]) or not 0<=clean<=total<=8192:
                    raise ValueError("Invalid matched external reversal")
                cells.append(f"{total:,} ({clean:,})")
            yield line(cells)
    yield ""
    yield ("All proposals use existing fits or their field projection. Two KS starts "
           "[match earlier fields](native/links.csv) at single precision and remain in all "
           "denominators. See [paired changes and adverse rates](native/policies.csv).")


def render(out, checked, complete):
    title = "Full table audit" if complete else "Selected table checks"
    sections = [f"# {title}",
                "Gain compares cumulative cost with taking zero from the initial state. "
                "The local checks instead start at the current controlled state."]
    for name, section in (("primary",primary), ("completion",completion), ("paths",withdrawals),
                          ("interventions",veto), ("charges",charges), ("refits",refits),
                          ("replay",replay), ("native",native)):
        if name in checked:
            sections.append("\n".join(section(out)))
    sections.append("[Audit record](verified.json) · [Reader logs](logs/). These checks "
                    "recalculate supplied records. They do not reproduce every simulation.")
    return "\n\n".join(sections)+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--complete", action="store_true")
    p.add_argument("--checked", nargs="+", required=True)
    args = p.parse_args()
    summary = render(args.out, args.checked, args.complete)
    with (args.out/"FINDINGS.md").open("x", encoding="utf8", newline="\n") as f:
        f.write(summary)
