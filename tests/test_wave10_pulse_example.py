"""The portable selector demo must follow the unmodified research kernels on CPU."""
import importlib
import sys
from zipfile import ZipFile

import pytest
import torch

from pde_wm import wave10_veto as veto, wave10_margin as margin, wave10_charge as charge
from pde_wm.wave10 import observer, replication
from scripts import build_wave10_example as package


@pytest.fixture
def portable(tmp_path, monkeypatch):
    for key in ("ROCR_VISIBLE_DEVICES","CUDA_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES"):
        monkeypatch.setenv(key,"")
    z = tmp_path/"example.zip"
    package.build(z)
    files = package.sources()
    with ZipFile(z) as archive:
        assert sorted(archive.namelist()) == sorted(files)
        for k, v in files.items():
            assert archive.read(k) == v
            if k.endswith(".py"):
                assert all(x not in v for x in (b"import pde_wm", b"from pde_wm", b"from scripts", b"torch.load"))
            (tmp_path/k).write_bytes(v)
    keys = [k[:-3] for k in files if k.endswith(".py")]
    old = {k:sys.modules.pop(k) for k in keys if k in sys.modules}
    threads = torch.get_num_threads()
    monkeypatch.syspath_prepend(str(tmp_path))
    with torch.random.fork_rng(devices=[]):
        try:
            torch.set_num_threads(1)
            yield importlib.import_module("pulses")
        finally:
            torch.set_num_threads(threads)
            for k in keys:
                sys.modules.pop(k,None)
            sys.modules.update(old)


def test_cpu_branches_match_research_code(portable, monkeypatch):
    models, fit, training = portable.training("jets", False, None, True)
    assert fit["updates"] == 6 and set(models) == {"contrast","state","direct","fir"}
    cuts = ((1,2), (1,4), (3,2), (3,4))
    monkeypatch.setattr(veto, "CUTS", cuts)
    monkeypatch.setattr(veto, "LABELS", (*veto.LABELS[:11], *(f"{veto.ARMS[j]}_{h}" for j,h in cuts)))
    for name, native in (("veto",veto), ("margin",margin), ("charge",charge)):
        bank, proof = portable.bank_for("jets", name, False, None)
        assert training.isdisjoint(proof["starts"])
        original, ref = veto.inputs("jets", proof["seed_initial"], proof["seed"], n=2, horizon=8)
        assert proof == {**ref,"retained":2,"seed_initial":proof["seed_initial"]}
        torch.testing.assert_close(bank, original, atol=0, rtol=0)
        if name=="veto":
            matched = proof
        elif name=="margin":
            assert proof==matched
        else:
            assert set(proof["starts"]).isdisjoint(matched["starts"])
        def shrink(x):
            x = margin.subset(x, 1)
            return {k:v[:,:5] if k in ("noise","drive") else v for k,v in x.items()}
        trace, result, ends = portable.simulate("jets",name,"low",models,shrink(bank),False)
        assert ends == (2,4,5)
        readers = {k:observer.Causal(m) for k,m in models.items()}
        policy = readers if name=="veto" else readers["contrast"]
        expected = native.simulate(shrink(original),"jets","low",policy,device="cpu",verbose=False)
        torch.testing.assert_close(trace, expected, atol=0, rtol=0, equal_nan=True)
        findings = native.audit(expected, ends, cuts) if name=="veto" else native.audit(expected, ends)
        assert result == findings
        assert list(result["rows"]) == list(native.LABELS)
        assert portable.veto.CUTS[0] == (1,50)


def test_block_recipes_and_restoration(portable, tmp_path, monkeypatch):
    assert portable.veto.SOURCES == replication.BLOCKS
    assert portable.veto.BLOCKS == veto.BLOCKS and portable.charge.BLOCKS == charge.BLOCKS
    before = portable.lib.DATASET, portable.lib.LABEL
    def stop(*args):
        assert (portable.lib.DATASET, portable.lib.LABEL) == replication.BLOCKS[31]
        raise RuntimeError("no actual refit")
    monkeypatch.setattr(portable, "_training", stop)
    with pytest.raises(RuntimeError, match="no actual"):
        portable.training("jets",True,31,False)
    assert (portable.lib.DATASET, portable.lib.LABEL) == before
    with pytest.raises(ValueError, match="study-size"):
        portable.run("jets",tmp_path/"invalid",["veto"],["low"],block=0)
    with pytest.raises(ValueError, match="once"):
        portable.run("jets",tmp_path/"invalid",["margin","margin"],["low"])


def test_changed_selector_rejected(monkeypatch):
    monkeypatch.setitem(package.PULSE_PINS, "charge","a"*64)
    with pytest.raises(ValueError,match="Changed pulse"):
        package.pulse_sources()
