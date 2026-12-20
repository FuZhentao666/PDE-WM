"""Review historical links without fitting or evaluating a new policy."""
import pytest

from scripts import run_wave10_cg_overlap as audit


def test_original_roster_and_source_unchanged(monkeypatch):
    monkeypatch.setenv("WAVE10_COMMIT","0"*40)
    new = audit.pins()
    original = new["strict_lock"]
    for key in ("protocol_sha256","jobs","config_sha256","plan_id"):
        assert new[key]==original[key]
    assert original["source_sha256"]=="0f96e217e11d9f869ef77e03c72f0d8e7fdec22f01104b48e079c9a0bb6a27c9"


def test_duplicates_cannot_be_ignored():
    observed = [("cg_ks",i,d,seed,"f32",digest) for i,d,seed,_,_,_,digest in audit.LINKS]
    for wrong in ([],observed[:-1],observed*2,[(*observed[0][:-2],"f64","unregistered"),observed[1]]):
        with pytest.raises(ValueError,match="historical field overlap"):
            audit.audit_links(wrong,{})


def test_native_pair_identities():
    pytest.importorskip("controlgym")
    root = audit.ROOT/"results/wave10_archive/cg_blocks"
    if not root.is_dir():
        pytest.skip("Historical public records not present")
    _,banks,_ = audit.ex.records(root)
    observed = [("cg_ks",i,d,seed,"f32",digest) for i,d,seed,_,_,_,digest in audit.LINKS]
    # Native last-bit identities depend on the platform. Check cross-platform
    # prior hashes through the archived preflight, then use native replay where available.
    for _,_,_,part,earlier,old,digest in audit.LINKS:
        pos = old-int(audit.ex.cg._seeds("cg_ks",earlier,part,1)[0][0])
        assert banks["cg_ks",earlier]["initial_ids_f32"][part][pos]==digest
        _,x = audit.ex.cg._initial("cg_ks",[old])
        if audit.ex.prior.starts(x)["f64"][0]!=banks["cg_ks",earlier]["initial_ids"][part][pos]:
            pytest.skip("Native double fields differ from original runtime")
    rows = audit.audit_links(observed,banks)
    assert len(rows)==2 and all(0<r["max_abs"]<2.e-9 for r in rows)
