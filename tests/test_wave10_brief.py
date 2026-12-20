"""Check the reading guide against deliberately varied small tables."""
from itertools import product
import csv

import pytest

from paper.wave10.review import brief
from scripts.build_wave10_supplement import SOURCE, clean_text


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as f:
        output = csv.DictWriter(f, list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def test_summary_uses_the_current_reader_output(tmp_path):
    clean_text("brief.py", (SOURCE/"brief.py").read_bytes())
    rows = [dict(env=e, reference=r, delta_gain_pp=1.2, adjusted_lo=-.27, adjusted_hi=4.06,
                 wins=17, failed_blocks=1, invalid_pairs=0)
            for e,r in product(brief.TASKS,brief.REFERENCES)]
    rows[0].update(delta_gain_pp=None, adjusted_lo=None, adjusted_hi=None, invalid_pairs=1, wins=9)
    path = tmp_path/"primary/primary.csv"
    write(path,rows)
    out = brief.render(tmp_path,{"primary"},False)
    assert "Selected table checks" in out and "unavailable · **9/32**" in out
    assert out.count("1.200 [-0.270, 4.060]") == 11 and out.count("17/32") == 11
    assert "upper bounds" not in out and "reversal" not in out
    for change in ({"invalid_pairs":0},{"wins":32},{"env":rows[-1]["env"],"reference":rows[-1]["reference"]}):
        write(path,[{**rows[0],**change},*rows[1:]])
        with pytest.raises(ValueError):
            brief.render(tmp_path,{"primary"},False)


def test_counts_and_interval_edge_cases():
    assert brief.count(.5,512) == 256
    for value in (.0001,-1.,1.001):
        with pytest.raises(ValueError):
            brief.count(value,512)
    assert brief.interval(dict(mean="nan",ci_low="",ci_high="nan")) == "unavailable"
    with pytest.raises(ValueError):
        brief.interval(dict(mean="nan",ci_low="0",ci_high="nan"))


def test_policy_specific_event_requirement(tmp_path):
    folder = tmp_path/"charges/recomputed.csv"
    rows = [dict(table="agreement", env=e, horizon="500", arm=p+"_"+r, other="", scheme="",
                 metric=k, mean=8/512 if k=="reversal" or r.startswith("each") else 2/512)
            for e,p,r,k in product(("jets","turb"), ("oracle","contrast"),
                                   ("sum2","sum4","each2","each4"), ("separate","reversal"))]
    write(folder,rows)
    assert brief.render(tmp_path,{"charges"},False).count("| 8 | 8 | 8 | 8 |") == 4
    rows[-2]["mean"] = 7/512
    write(folder,rows)
    with pytest.raises(ValueError, match="own constraints"):
        brief.render(tmp_path,{"charges"},False)


def test_missing_endpoint_limits_round_outward(tmp_path):
    write(tmp_path/"completion_pairs.csv", [
        dict(env="turb", arm="contrast", other="zero", split=k, sup_hi=x)
        for k,x in [("cross","-1.2001"),("block","1.2001")]])
    write(tmp_path/"completion.csv", [
        dict(env="turb", arm="contrast", split=k, missing=m, cells=n)
        for k,m,n in [("cross",1,10240),("block",2,8192)]])
    s=brief.render(tmp_path,{"completion"},False)
    assert "-1.20% and 1.21%" in s and "1/10,240" in s and "2/8,192" in s


def test_veto_agreement_is_distinct_from_a_single_grid(tmp_path):
    rows = []
    for env, arm in product(("jets","turb"), ("contrast","state","direct","fir","oracle")):
        for part, scheme, metric, value in (
                ("agreement","","strict_rate",9/2048),
                ("agreement","","strict_count",9/32),
                ("policy","fine","gain",-1.25),
                ("policy","wide","gain",2.75)):
            rows.append(dict(env=env, study="veto", arm=arm+"_veto", other="", table=part,
                             horizon="500", scheme=scheme, metric=metric, mean=value,
                             ci_low=-1.75,ci_high=-.75))
    dest=tmp_path/"interventions/recomputed.csv"
    write(dest,rows)
    text=brief.render(tmp_path,{"interventions"},False)
    assert text.count("| 9 | -1.25 [-1.75, -0.75]") == 10
    assert "2.75" not in text
    rows[1]["mean"]=11/32
    write(dest,rows)
    with pytest.raises(ValueError, match="counts disagree"):
        brief.render(tmp_path,{"interventions"},False)


def test_external_horizon_and_tie_handling(tmp_path):
    tab=[dict(task=e,rule=k,objective=k,proposal=m,horizon=100,starts=8192,
              violations=0,reversals=1001,clean_reversals=999) for e,k,m in product(
              ("cg_ks","cg_ac","cg_burgers"),("project","native"),
              ("contrast","state","direct","fir","adaptive_linear","field"))]
    write(tmp_path/"native/checks.csv",tab)
    write(tmp_path/"native/links.csv",[dict(precision="f32")]*2)
    match = [dict(task=e,proposal=m,horizon=100,both=800,project_only=201,native_only=201,
                  both_rate=800/8192,both_rate_lo=.01,both_rate_hi=.20,both_majority=3,
                  both_over_100bp=400) for e,m in product(
                  ("cg_ks","cg_ac","cg_burgers"),("contrast","state","direct","fir","adaptive_linear","field"))]
    write(tmp_path/"native/matching.csv",match)
    text=brief.render(tmp_path,{"native"},False)
    assert text.count("1,001 (999)")==36 and "At 100 decisions" in text
    assert "800 reversals" in text and "On 400 starts" in text
    match[3]["project_only"]=202
    write(tmp_path/"native/matching.csv",match)
    with pytest.raises(ValueError,match="margins"):
        brief.render(tmp_path,{"native"},False)
    tab[33]["clean_reversals"]=1002
    write(tmp_path/"native/checks.csv",tab)
    with pytest.raises(ValueError,match="external reversal"):
        brief.render(tmp_path,{"native"},False)

def test_fixed_and_feedback_order_and_single_fit(tmp_path):
    points,changes=[],[]
    for arm in ("contrast","state","direct","fir"):
        n=1280 if arm=="fir" else 10240
        for m,s in (("fixed",0),("online",1)):
            points.append(dict(environment="turb", arm=arm, scope="all", mode=m, horizon=500,
                               paths=n, physical=(1-s)/n, adverse=(2+s)/n, physical_count=1-s, adverse_count=2+s))
        for key,d in (("physical",-1),("adverse",1)):
            changes.append(dict(environment="turb", arm=arm, scope="all", reference="fixed", metric=key,
                                horizon=500, paths=n, delta=d/n, undefined=0, low=-.1, high=.1))
    write(tmp_path/"replay/endpoints.csv",points)
    path=tmp_path/"replay/differences.csv"
    write(path,changes)
    text=brief.render(tmp_path,{"replay"},False)
    assert "| FIR | 1 | 0 | 2 | 3 | 0.078" in text and "| C | 1 | 0 | 2 | 3 | 0.010" in text
    changes[-1]["delta"]*=-1
    write(path,changes)
    with pytest.raises(ValueError,match="paired replay"):
        brief.render(tmp_path,{"replay"},False)


def test_selected_case_does_not_count_starts_twice(tmp_path):
    spec = ((64,21,40),(128,42,40),(128,42,80),(128,42,160),
            (192,63,80),(192,63,160),(256,84,80),(256,84,160))
    path=tmp_path/"field/recomputed.csv"
    tab=[dict(method=mode,grid=n,cutoff=k,steps=s,slot=i,horizon=500,
              valid=1,gain=-1 if i==15 else 2,individual_bad=0,cumulative_bad=0,
              immediate_pp=2,preview_pp=1,reversal=int(i==15),
              physical=int(i==0),untreated_alarm=int(i==0),readout_alarm=0)
         for mode,grids in (("flux",spec),("gradient",(spec[0],spec[2]))) for n,k,s in grids
         for i in (range(16) if mode=="flux" else (15,))]
    tab[-1].update(valid=0,gain="",reversal=0)
    write(path,tab)
    text=brief.render(tmp_path,{"field"},False)
    assert "flux | 256 | 84 | 80 | -1 | 1 | 1 | 0 | 16" in text
    assert "gradient | 128 | 42 | 80 | undefined | 0 | 0 | 1 | 1" in text
    tab[-1]["reversal"]=1
    write(path,tab)
    with pytest.raises(ValueError,match="field event"):
        brief.render(tmp_path,{"field"},False)
