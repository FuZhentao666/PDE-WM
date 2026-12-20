"""A small value alphabet with the complete registered array dimensions, no live inputs."""
import json
import numpy as np
import pytest
from zipfile import ZipFile
from scripts import build_wave10_confirmation_packet as pack
from paper.wave10.review import confirmation_audit as mini
from paper.wave10.review import risk_block_audit as audit


def cases():
    x = pack.empty()
    x["zero"][:] = x["plan_zero"][:] = 100
    x["cost"][:] = x["plan_cost"][:] = 101
    x["plan_cost"][:24,3] = 90.
    x["cost"][0,:23,1] = 95.
    x["cost"][1,:,0] = 85.
    x["probability"][:] = .5
    x["favorable"][:] = True
    x["probability"][:,:,:,:,5] = (x["cost"] > 100.)
    x["probability"][0,:,6,0,5] = 0.
    x["value"][:] = x["priced"][:] = 1
    x["value"][:,:,4] = 0.
    return x


def test_predefined_votes_and_invalids():
    x = cases()
    # One invalid held-phase denominator affects both the physical comparison
    # and the checked prefix task. The bad raw trajectory affects only its own task.
    x["zero"][1,2,2,0,0] = 0.
    x["bad"][1,5,2,1,42] = True
    rows, report = mini.rebuild(x)
    values = [audit.margins(audit.blocks(rows), j) for j in range(32)]
    assert [sum(min(v[t].values()) > 0 and np.isfinite(list(v[t].values())).all() for v in values)
            for t in audit.TESTS] == [23, 31, 24, 0, 31, 32, 31, 32]
    assert sum(q["invalid"] for q in report) == 2
    assert sum(np.isnan(q["gain"]) for q in report) == 2


def test_receipt_and_score_failures():
    x = cases()
    x["outcome"][0,2,1] = 1.
    with pytest.raises(AssertionError):
        mini.rebuild(x)
    x["outcome"][:] = 0.
    x["probability"][0,0,0,0,0,0] = 1.01
    with pytest.raises(ValueError, match="probability"):
        mini.rebuild(x)


def test_standalone_anonymous_reader(tmp_path):
    packet = tmp_path/"toy.zip"
    pack.emit_checked(cases(), packet)
    root = tmp_path/"test"
    with ZipFile(packet) as f:
        f.extractall(root)
    mini.run(root, tmp_path/"out")
    a = json.loads((tmp_path/"out"/"tests.json").read_bytes())["primary"]
    assert [a[t]["wins"] for t in audit.TESTS] == [23, 32, 24, 0, 32, 32, 32, 32]
    assert not a[audit.TESTS[0]]["reject"] and a[audit.TESTS[2]]["reject"]
    (root/"unlisted.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="package roster"):
        mini.verify_files(root)
    (root/"README.md").write_bytes(b"altered")
    with pytest.raises(ValueError, match="input mismatch"):
        mini.verify_files(root)
