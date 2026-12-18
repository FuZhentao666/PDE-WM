import hashlib
import os

import pytest

from scripts.verify_wave10_cfs import validate_payload,digest


def test_new_timestamp_requires_the_original_bytes(tmp_path):
    p=tmp_path/"synthetic"
    p.write_bytes(b"original")
    t=p.stat().st_mtime_ns
    info=dict(path=p.as_posix(),actual_sha256=hashlib.sha256(b"original").hexdigest())
    old=[8,t,digest(info)]
    os.utime(p,ns=(t,t+10_000_000_000))
    assert validate_payload(p,old,info)==[8,p.stat().st_mtime_ns,old[2]]
    assert old[1]==t
    p.write_bytes(b"replaced")
    os.utime(p,ns=(t,t))
    with pytest.raises(ValueError,match="bytes differ"):
        validate_payload(p,old,info)
    with pytest.raises(ValueError,match="attestation"):
        validate_payload(p,old,dict(info,actual_sha256=hashlib.sha256(b"replaced").hexdigest()))
    q=tmp_path/"substitute"
    q.write_bytes(b"original")
    with pytest.raises(ValueError,match="attestation"):
        validate_payload(q,old,info)
    p.write_bytes(b"original+")
    with pytest.raises(ValueError,match="attestation"):
        validate_payload(p,old,info)
