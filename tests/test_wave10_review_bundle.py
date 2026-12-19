from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest

from paper.wave10.review import audit, interventions as iv, verify
from scripts.build_wave10_supplement import SOURCE, clean_text


def fixture():
    arrays, status = {}, {}
    zero = np.ones((1, 1, 64, 2))
    zero[..., 0] = 10
    zero[0, 0, 3, 0] = np.nan
    arrays["jets", "zero", "path"] = zero
    idx, stages, refs, take = [], [], [], []
    for i, arm in enumerate(verify.ARMS):
        path = np.zeros((1, 1, 64, 4))
        path[..., 0] = 9
        path[0, 0, 1] = [11, .1, 1, 3]
        path[0, 0, 2] = [11, 0, 0, 0]
        times = -np.ones((1, 1, 64, 5))
        times[0, 0, 4] = [300, 300, -1, 300, 300]
        path[0, 0, 4, 2] = np.nan
        order = np.full((1, 1, 64, 13), np.nan)
        order[..., 0] = 1
        order[..., 1] = -1
        order[0, 0, 4, 0] = 0
        order[0, 0, 1, 1:7] = [8+i, 1, .5, 1, 4, 3]
        order[0, 0, 2, 1:7] = [50, 1, .5, 1, 4, 4]
        for part, value in zip(("path", "time", "order"), (path, times, order)):
            arrays["jets", arm, part] = value
        status[arm] = dict(valid=[k not in (3, 4) for k in range(64)],
                           intact=[k != 4 for k in range(64)],
                           strict=[k == 1 for k in range(64)],
                           first=[-1, 8+i, 50]+[-1]*61)
        for timing, chosen in enumerate(([1, 2], [k for k in range(64) if k != 4])):
            for k in chosen:
                idx.append([i, timing, k])
                stages.append(50 if timing else status[arm]["first"][k])
                refs.append([2, 1.5, 1, 4, 3 if k == 1 else 5])
                take.append(k == 1)
    return arrays, dict(env="jets", scheme="low", block=0, status=status), dict(
        index=np.array(idx), period=np.array(stages), reference=np.array(refs), accepted=np.array(take))


def test_schema_and_identity():
    assert len(audit.ALL) == 28
    for arm in verify.ARMS:
        layout = iv.layout("veto", arm)
        assert {k: list(layout[k]) for k in verify.FIELDS} == verify.FIELDS
    for k in ("verify.py", "GUIDE.md"):
        clean_text(k, (SOURCE/k).read_bytes())
    assert verify.match_block(*fixture(), 0) == (4, 2, 126)


@pytest.mark.parametrize("item", ["intact", "first", "strict", "valid"])
def test_missing_or_reclassified_status(item):
    a, job, data = fixture()
    status = job["status"]["oracle_veto"][item]
    status[1] = -1 if item == "first" else False
    with pytest.raises(ValueError, match="Eligibility"):
        verify.match_block(a, job, data, 0)


@pytest.mark.parametrize("key,where", [
    ("period", 0), ("period", 2), ("index", (0, 2)), ("index", (4, 0)),
    ("reference", (0, 0)), ("reference", (0, 1)), ("reference", (0, 2)),
    ("reference", (0, 3)), ("reference", (0, 4)), ("accepted", 0),
])
def test_excess_reference_and_order(key, where):
    a, job, data = fixture()
    data[key][where] = 0 if key == "accepted" else data[key][where]+1
    with pytest.raises(ValueError, match="disagree|displaced"):
        verify.match_block(a, job, data, 0)


def test_only_flat_unlinked_files(tmp_path):
    for k in verify.FILES:
        (tmp_path/k).write_bytes(k.encode())
    (tmp_path/"SHA256SUMS").write_bytes(verify.checksums(tmp_path))
    (tmp_path/"inputs.zip").write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="checksum"):
        verify.verify(tmp_path, tmp_path/"out", quick=True)
    assert not (tmp_path/"out").exists()
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        z.writestr("../other", b"")
    with pytest.raises(ValueError, match="filename"):
        verify.unpack(buf, tmp_path/"folder")
    assert not (tmp_path/"other").exists()
