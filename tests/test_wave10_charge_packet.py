"""Cross-check the independent matched-start charge reader using artificial data only."""
import hashlib
from itertools import islice

import numpy as np
import pytest

from paper.wave10.review import charges as reader
from pde_wm.wave10_batch_stats import estimate
from scripts import build_wave10_charge_packet as writer, run_wave10_charge as plan
from scripts import build_wave10_supplement as supplement, summarize_wave10_charge as official


def inputs():
    idx = np.arange(16)
    for c in plan.tasks():
        j = reader.SCHEMES.index(c["scheme"])
        b = c["block"]
        rows = {}
        for i, k in enumerate(reader.ARMS):
            row = rows[k] = {f: [-1]*16 for f in reader.ALARMS}
            if i == 0:
                row["physical"][5] = 296
            if i == 1 and j == 0 and b == 0:
                row["numerical"][12] = 100
            if i == 5:
                row["latent"][1] = 127
            row["by_horizon"] = {}
            for h in reader.ENDS:
                base = h*(1+.02*j+.002*idx+.001*b)
                values = row["by_horizon"][str(h)] = {"cost": base}
                if i:
                    values["cost"] = base+.002*h*(idx-2-j)
                    values.update(fee=base*.01, instant=base*.01, preview=base*.02, slack=base*.005,
                                  nonzero=idx+1, changed=idx, trial_gap=idx*.03,
                                  prefix_bad=idx*0, prefix_min=idx*0)
                    loss = (i % 2 == 1) & (idx > 9)
                    values.update(individual_min=-.01*loss, individual_bad=loss.astype(int))
        group = str((c["env"], b))
        identity = {k: [hashlib.sha256(f"{group} {k} {t}".encode()).hexdigest() for t in idx]
                    for k in ("starts", "projected")}
        yield dict(configuration=c, metrics=dict(rows=rows, initial=idx*.1, input_id=group), **identity)


@pytest.fixture(scope="module")
def panel():
    return writer.pack_records(inputs())


def test_independent_every_statistic(panel):
    assert set(reader.comparisons()) == set(official.PAIRS)
    blocks = reader.statistics(panel)
    cross, products = {}, {k: [] for k in official.GROUPS}
    for r in islice(inputs(), 6):
        official.process(r, products, cross)
    for (env, ds, h, arm), parts in cross.items():
        products["agreement"].append(dict(env=env, dataset=ds, horizon=h, arm=arm, **official.agreement(parts)))
    tested = set()
    for table, items in products.items():
        for row in items:
            arm = row.get("arm", row.get("left"))
            for k in set(row)-set(official.GROUPS[table])-{"dataset"}:
                key = table, row["env"], row.get("scheme", ""), str(row["horizon"]), arm, row.get("right", ""), k
                assert key not in tested
                tested.add(key)
                x, y = blocks[key][0], row[k]
                if y is None:
                    assert np.isnan(x)
                else:
                    assert x == pytest.approx(y, abs=1.e-11)
    assert tested == set(blocks)
    k = "agreement", "turb", "", "500", "contrast_sum2", ""
    assert blocks[k+("count",)].tolist() == [10]+[11]*31
    assert blocks[k+("each_count",)].tolist() == [5]*32
    assert blocks[k+("majority",)].tolist() == [False]+[True]*31


@pytest.mark.parametrize("change", ["identity", "alarm", "fee", "separate", "changed", "gap", "step", "mask"])
def test_detect_corruption(panel, change):
    data = {k: x.copy() for k, x in panel.items()}
    row = data["prefixes"][0, 0, 0, 2, -1, 0]
    if change == "identity":
        data["identity"][0, 1] = data["identity"][0, 0]
    elif change == "alarm":
        data["alarms"][0, 0, 1, 0, 0, 2] = 100
    elif change == "fee":
        row[1] = row[0]+1
    elif change == "separate":
        row[5], row[7] = -.01, 1
    elif change == "changed":
        row[-2] = .3
    elif change == "gap":
        row[-1] = 1
    elif change == "step":
        data["initial"][0, 2, 1, 0] += 1.
    elif change == "mask":
        row[0] = np.nan
    with pytest.raises(ValueError):
        reader.statistics(data)


def test_one_block_one_contribution(tmp_path, panel):
    rng = np.random.default_rng(65)
    blocks = {("a", str(i)): rng.normal(size=32) for i in range(11)}
    blocks["b", "x"] = np.r_[np.ones(31), np.nan]
    result = reader.intervals(blocks)
    for key, values in blocks.items():
        ref = estimate(values)
        assert result[key] == pytest.approx(tuple(ref[x] for x in ("mean", "ci_low", "ci_high")))
    with pytest.raises(ValueError, match="Missing panel"):
        writer.pack_records(islice(inputs(), 1))
    record = next(inputs())
    with pytest.raises(ValueError, match="Misassigned"):
        writer.pack_records([record, record])
    for k in ("charges.py", "CHARGES.md"):
        supplement.clean_text(k, (writer.SOURCE/k).read_bytes())
    ref = reader.intervals(reader.statistics(panel))
    out = tmp_path/"charges-audit.zip"
    writer.package(panel, ref, out)
    assert len(supplement.member(tmp_path, "charges")) == 64


def make_tables(root, panel):
    import json
    from pde_wm.wave10.study import write_csv
    dest = root/"wave10_archive/charge"
    dest.mkdir(parents=True)
    report = dict(jobs=192, fresh_starts=1024, blocks_per_task=32, periods=13824000,
                  solver_advances=185425920, new_tests=0, bootstrap_seed=20261217, bootstrap_draws=20000,
                  verified=dict(commands=12288000, fractions=61440000, continuations=122449920))
    (dest/"validation.json").write_text(json.dumps(report), encoding="ascii")
    rows = {k: [] for k in official.GROUPS}
    matching = []
    stats = reader.statistics(panel, matching)
    write_csv(dest/"matching.csv", matching)
    assert len(stats) == 17800
    for key, x in stats.items():
        table, env, scheme, h, arm, other, k = key
        value = dict(env=env, horizon=h, metric=k, blocks=32, missing_blocks=int((~np.isfinite(x)).sum()))
        if scheme:
            value.update(scheme=scheme)
        if other:
            value.update(left=arm, right=other)
        else:
            value.update(arm=arm)
        v = float(np.mean(x)) if np.isfinite(x).all() else None
        rows[table].append(dict(**value, mean=v, ci_low=v, ci_high=v))
    for table, content in rows.items():
        write_csv(dest/(table+".csv"), content)
    return dest


def test_linked_tables_and_plot(tmp_path, panel):
    from scripts import plot_wave10_charge as show
    from scripts import wave10_report_followups as f
    dest = make_tables(tmp_path, panel)
    assert set(writer.reference(dest)) == set(reader.statistics(panel))
    text = f.charge(dest.parent)
    assert "12,288,000" in text and "185,425,920" in text
    assert "事后交叉计数" in text
    m = dest/"matching.csv"
    original = m.read_text(encoding="ascii")
    fields = original.splitlines()
    row = fields[1].split(",")
    row[5:7] = ["0", "1"]
    fields[1] = ",".join(row)
    m.write_text("\n".join(fields)+"\n", encoding="ascii")
    with pytest.raises(ValueError, match="reversal flags"):
        f.charge(dest.parent)
    m.write_text(original,encoding="ascii")
    show.draw(tmp_path, tmp_path)
    assert (tmp_path/"charge.png").stat().st_size > 5000
    data = (dest/"validation.json").read_text(encoding="ascii").replace("12288000", "12287999")
    (dest/"validation.json").write_text(data)
    with pytest.raises(ValueError, match="Unverified"):
        f.charge(dest.parent)

def test_memberships_are_recovered_from_ordered_starts(panel):
    cross, products = {}, {k: [] for k in official.GROUPS}
    for record in inputs():
        official.process(record, products, cross, ends=(500,))
    expected = official.matching(cross)
    actual = []
    reader.statistics(panel, actual)
    assert actual == expected and len(actual) == 2048
    first = actual[12]
    assert first["sum2_valid"] == first["sum2_joint"] == first["sum2_separate"] == 0
    assert first["each2_valid"] == first["each2_joint"] == first["each2_separate"] == 1
    assert first["sum4_joint"] == 1 and first["sum4_separate"] == 0
