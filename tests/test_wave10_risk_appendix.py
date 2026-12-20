from pathlib import Path
import csv
import shutil

import pytest

from paper.wave10.review import risk_appendix as app

DATA=Path(__file__).resolve().parents[1]/"results"/"wave10_risk"/"development"


def test_keep_failures_and_selection_counts(tmp_path):
    app.build(DATA,tmp_path)
    def lines(k):
        rows=(tmp_path/("decision-"+k+".tex")).read_text().splitlines()
        assert rows[-1]==r"\bottomrule"
        return [r for r in rows if r.endswith(r"\\")]
    p,g,h=map(lines,("plans","gates","horizons"))
    assert (len(p),len(g),len(h))==(24,30,5)
    assert all(len(r.split(" & "))==13 for r in p+g)
    assert all(len(r.split(" & "))==11 for r in h)
    bad,=[r for r in p if r.startswith("Joint R ")]
    assert "--- & --- & 173 & 19 & 33" in bad
    for group,n in (("C",0),("D",31)):
        row,=[r for r in g if r.startswith(group+" Scaled ")]
        assert int(row.split(" & ")[4])==n
    assert app.fmt(.0001)=="$<.01$"
    assert app.fmt(-.0001)=="$>-.01$"
    with pytest.raises(ValueError):
        app.fmt("inf")


def test_no_survivor_mean_in_appendix(tmp_path):
    shutil.copyfile(DATA/"costs.csv",tmp_path/"costs.csv")
    with (DATA/"methods.csv").open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    wrong=next(x for x in rows if int(x["invalid"]))
    wrong["gain"]="0.02"
    with (tmp_path/"methods.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError,match="unconditional statistic"):
        app.data(tmp_path)
