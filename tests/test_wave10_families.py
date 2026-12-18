"""Four-family audit tests use only constructed votes."""
import csv
import math

import pytest

from scripts import check_wave10_families as f


def fixture(folder):
    for name,count in f.FAMILIES.items():
        headers = f.FIELDS[name]
        out = folder/name
        out.mkdir()
        tests,events = [],[]
        for env,size in f.TASKS[name].items():
            for j in range(size):
                wins = 24+j%4
                a,b = headers[1:3]
                key = {headers[0]:env,a:f"condition{j}"}
                if b:
                    key[b] = "reference"
                raw = sum(math.comb(32,k) for k in range(wins,33))/2**32
                row = dict(key,wins=wins)
                row.update({headers[4]:32,headers[5]:raw,headers[6]:min(1,count*raw),
                            headers[7]:f.exact(wins,count)[2],headers[8]:int(count*raw<=.05)})
                if name=="return":
                    row["pooled_adjusted"] = min(1,101*raw)
                if name=="phase":
                    row["sensitivity_85"] = min(1,85*raw)
                if name=="cg_blocks":
                    row["pooled"] = min(1,155*raw)
                tests.append(row)
                if name!="return":
                    for i,ds in enumerate(f.labels(name)):
                        event = dict(key,win=int(i<wins))
                        event[headers[3]] = ds
                        if name=="replication":
                            event["training_label"] = 601+2*i
                        if name=="cg_blocks":
                            event["label"] = 1201+2*i
                        events.append(event)
            if name=="return":
                for i,ds in enumerate(f.labels(name)):
                    events.append(dict(env=env,train_ds=ds,**{f"condition{k}":int(i<24+k%4) for k in range(size)}))
        for filename,rows in (("tests" if name=="return" else "sign_tests",tests),
                              ("batch_events" if name in ("phase","replication") else "events",events)):
            with (out/(filename+".csv")).open("w",encoding="utf-8",newline="") as file:
                w = csv.DictWriter(file,fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)


def test_exact_thresholds():
    assert f.ALL==155
    assert f.exact(0,155)==(1.,1.,0.,0)
    assert f.exact(32,155)[2]==pytest.approx((.05/155)**(1/32))
    for size in (16,32,53,54,155):
        assert not f.exact(24,size)[3]
        assert f.exact(25,size)[3]==int(size<=32)
        assert f.exact(26,size)[3]
    assert f.exact(26,155)[1]==pytest.approx(.04146658699028,abs=1.e-11)


def test_complete_recount_and_missing_block(tmp_path):
    fixture(tmp_path)
    rows,d = f.audit(tmp_path)
    assert len(rows)==d["assigned"]==155 and d["votes"]==4960
    assert d["passed"]>d["retained"]
    assert all((r["wins"]==25 and r["original_size"]<=32)==bool(r["changes"]) for r in rows)
    path = tmp_path/"return/events.csv"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1])+"\n")
    with pytest.raises(ValueError):
        f.audit(tmp_path)


def test_wrong_pair_invalidates_summary(tmp_path):
    fixture(tmp_path)
    p = tmp_path/"replication/batch_events.csv"
    p.write_text(p.read_text().replace("601","999",1))
    with pytest.raises(ValueError):
        f.audit(tmp_path)
