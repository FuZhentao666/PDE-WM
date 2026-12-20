"""Ensure the published narrative keeps failed rows, denominators and evidence links."""
from pathlib import Path
import re

import pytest

from scripts import build_wave10_report as report

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/"results"


def test_public_report_round_trip_and_status():
    checked=(RESULTS/"wave10_analysis_report.md").read_text(encoding="utf-8")
    release=report.read(RESULTS/"wave10_manifest.json")
    final=all(release.get(key,{}).get("complete") for key in ("integrated","technical"))
    assert report.report(RESULTS,not final)==checked
    assert ("阶段报告" in checked)==(not final)
    assert checked.count("\n| ---")>=29 and checked.count("![")>=11
    for event in ("9,357/10,240","7,438/8,192","181/1280","1079/8192","[-1.318, -1.308]","1,829"):
        assert event in checked
    assert "未向会议提交" in checked
    if not final:
        with pytest.raises(ValueError,match="integrated"):
            report.report(RESULTS,False)


def test_claim_map_links_resolve():
    path=ROOT/"docs/WAVE10_CLAIM_MAP.md"
    links=re.findall(r"\]\(([^)]+)\)",path.read_text(encoding="utf-8"))
    assert len(links)>=46
    for link in links:
        if link.startswith("https://"):
            continue
        f=(path.parent/link.split("#")[0]).resolve()
        assert f.is_relative_to(ROOT) and f.is_file(),link


@pytest.mark.parametrize("broken",["| NaN |","| inf |","| None |","[gone](missing.csv)","~~~",
                                   "| a | b |\n| --- | --- |\n| lost |","## 8　repeat"])
def test_report_rejects_bad_cells_sections_and_links(tmp_path,broken):
    headings="\n\n".join(f"## {i}　Section" for i in range(1,13))+"\n\n"
    assert report.validate(headings+"NaN is preserved in the historical audit",tmp_path)
    with pytest.raises(ValueError):
        report.validate(headings+broken,tmp_path)


def test_strict_cells():
    with pytest.raises(ValueError):
        report.fmt(float("nan"))
    with pytest.raises(ValueError):
        report.ci({"effect":"1","effect_lo":"","effect_hi":"2"},"effect")
    with pytest.raises(ValueError):
        report.table(["a","b"],[[4,"text|damage"]])
    assert report.fmt("")==report.fmt(None)=="—"
    assert report.fmt(0)=="0"
