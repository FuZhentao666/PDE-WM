"""End-to-end anonymous reader on artificial one-mode fields in a temporary directory.

The stub supplies only the parent records. No reserved study files are opened.
"""
from hashlib import sha256
import io
import zipfile

import numpy as np
import pytest

from paper.wave10.review import crossing as reader
from scripts import replay_wave10_crossing as replay, summarize_wave10_crossing as stats
from scripts import build_wave10_crossing_packet as packet


def mock_state(env, scheme):
    """The two incoming signs differ. With drive, the smaller field ends up larger."""
    nu, dt, n, k = reader.constants(env, scheme)
    modes = np.zeros((4, 2*k+1, k+1), dtype=complex)
    amplitude = np.array([-1., .97, 1.8, 0.])
    modes[:, 4, 0] = modes[:, -4, 0] = amplitude
    cost = []
    for law, rule in reader.CASES:
        rate = -nu*16 if "V" in law else 0.
        f = 1.8 if "F" in law else 0.
        start = amplitude[[0, 1, 1]]
        m = {"native": n, "half": 2*n, "exact": 0}[rule]
        if m:
            h = dt / m
            y = start.copy()
            for _ in range(m):
                a = rate*y+f
                b = rate*(y+h*a/2)+f
                c = rate*(y+h*b/2)+f
                d = rate*(y+h*c)+f
                y = y+h/6*(a+2*b+2*c+d)
        elif rate:
            y = (start+f/rate)*np.exp(rate*dt)-f/rate
        else:
            y = start+dt*f
        cost.append(y**2)
    costs = np.array(cost)
    assert costs[7, 0] < costs[7, 1]
    return modes, costs


def synthetic(folder):
    rows = []
    known = {}
    with zipfile.ZipFile(folder/"trials.zip", "w") as z:
        for j in range(192):
            env, scheme = reader.TASKS[j % 2], reader.GRIDS[j//64]
            key = (env, scheme)
            block = (j//2) % 32
            if key not in known:
                known[key] = mock_state(env, scheme)
            modes, costs = known[key]
            statuses, idx = {}, []
            for i, policy in enumerate(reader.POLICIES):
                eligible = (np.arange(64)+block) % 3 != 0
                first = np.where(eligible, 2, -1)
                statuses[policy] = dict(first=first.tolist(), intact=[True]*64, valid=[True]*64,
                                        strict=(eligible & (np.arange(64) % 4 == 1)).tolist())
                for ti, timing in enumerate(reader.TIMES):
                    for b in range(64):
                        if ti or eligible[b]:
                            idx.append([i, ti, b])
                    if block == 0:
                        label = "_".join([env, scheme, policy, timing])
                        replay.put(z, "fields/"+label+".npy", replay.array_bytes(modes))
            ix = np.array(idx, dtype=np.int64)
            n = len(ix)
            incoming = np.tile([1., .97**2], (n, 1))
            q = np.tile(costs[None], (n, 1, 1))
            ref = np.hstack((incoming, q[:, 7]))
            periods = np.where(ix[:, 1] == 0, 2, 50)
            data = dict(index=ix, fee=np.zeros(n), period=periods, costs=q, incoming=incoming,
                        field_sha256=np.array([replay.payload_hash(modes)]*n, dtype="S64"),
                        ok=np.ones(n, bool), prefix=np.zeros((n, 3)), reference=ref,
                        accepted=np.zeros(n, bool), proposal=np.zeros((n, 8)))
            buf = io.BytesIO()
            np.savez(buf, **data)
            raw = buf.getvalue()
            replay.put(z, f"jobs/{j:03d}.npz", raw)
            config = dict(env=env, scheme=scheme, ds=stats.s.BLOCKS[block][2])
            receipt = dict(binding=dict(status=statuses), result=sha256(raw).hexdigest(), batch_retry=0)
            rows.append((config, receipt, data))
    return rows


def test_joint_packet_with_synthetic_parents(tmp_path, monkeypatch):
    directory = tmp_path/"crossing"
    directory.mkdir()
    data = synthetic(directory)
    monkeypatch.setattr(stats, "read", lambda *args: iter(data))
    stats.summarize(directory, tmp_path/"veto", directory)
    from scripts import summarize_wave10_switches as switches
    switches.summarize(directory, tmp_path/"veto", directory)
    fn = tmp_path/"example.zip"
    metrics = packet.build(tmp_path, fn, stats_only=True)
    assert metrics["intervals"] == 576*27 and metrics["posthoc"] == 3384
    dest = tmp_path/"check"
    with zipfile.ZipFile(fn) as z:
        z.extractall(dest)
    case_table, examples = reader.read(dest)
    assert len(examples) == 24 and len(case_table) == 36
    assert reader.exercise(examples[0])[1]["entries"] == 60
    with (dest/"interventions.csv").open("a", encoding="utf8") as f:
        f.write("unexpected\n")
    with pytest.raises(ValueError, match="Digest"):
        reader.read(dest)
