"""Exercise the offline release path with two fake records only."""
import hashlib
import zipfile

import pytest
from paper.wave10.review import risk_receipts as rr


def fake(p):
    folder = p/"records"
    folder.mkdir()
    rows = []
    for i in range(2):
        blob = bytes(i+1)
        key = "examine_%04d_abcdef1234" % i
        (folder/(key+".npz")).write_bytes(blob)
        rows.append(dict(job=key, sha=hashlib.sha256(blob).hexdigest()))
    return rows, folder


def test_seal_checked_first(tmp_path):
    with pytest.raises(FileNotFoundError, match="lock.json"):
        rr.released(tmp_path/"no_registration", tmp_path/"no_summary")


def test_reproducible_and_exclusive(tmp_path):
    rows, folder = fake(tmp_path)
    a, b = tmp_path/"a.zip", tmp_path/"b.zip"
    assert rr.store_starts(rows, folder, a) == rr.store_starts(rows[::-1], folder, b)
    with zipfile.ZipFile(a) as z:
        assert z.namelist() == ["starts/"+r["job"]+".npz" for r in rows]
        for i, member in enumerate(z.infolist()):
            assert member.date_time == (1980, 1, 1, 0, 0, 0)
            assert z.read(member) == bytes(i+1)
    with pytest.raises(FileExistsError):
        rr.store_starts(rows, folder, a)


def test_row_damage(tmp_path):
    rows, folder = fake(tmp_path)
    out = tmp_path/"bad.zip"
    with pytest.raises(ValueError, match="roster"):
        rr.store_starts(rows[:1], folder, out)
    with pytest.raises(ValueError, match="repeated"):
        rr.store_starts(rows+rows, folder, out)
    with pytest.raises(ValueError, match="job name"):
        rr.store_starts([dict(rows[0], job="../"+rows[0]["job"])], folder, out)
    (folder/(rows[1]["job"]+".npz")).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="content mismatch"):
        rr.store_starts(rows, folder, out)


def test_aborted_attempt_charged_separately():
    clock = dict(card="3", seconds=2., start="2026-12-01T00:00:01+00:00", end="2026-12-01T00:00:03+00:00")
    rows = [dict(env="jets", kind="raw", attempts=[{}, clock]), dict(env="jets", kind="raw", attempts=[clock])]
    records = {r["final"]: r for r in rr.resource_table(rows)}
    assert len(records) == 2
    assert records[False]["recorded"] == 0 and records[False]["attempts"] == 1
    assert records[True]["worker_seconds"] == 4
    rows[1]["attempts"] = [{}]
    with pytest.raises(ValueError, match="missing job clock"):
        list(rr.resource_table(rows))


def test_finite_agreement_and_missing_data():
    q = dict(k=[None, 1., 2])
    rr.agree(q, dict(k=[None, 1.+1.e-14, 2]))
    with pytest.raises(ValueError):
        rr.agree(q, dict(k=[0., 1., 2]))
    with pytest.raises(ValueError):
        rr.agree(q, dict(k=[None, 1.1, 2]))
