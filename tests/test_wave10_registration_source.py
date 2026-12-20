"""An LF text match is insufficient for a registered Windows-source receipt."""
from io import BytesIO
import tarfile

import pytest

from scripts import verify_wave10_registration_source as source


def archive(records):
    blob = BytesIO()
    with tarfile.open(mode="w", fileobj=blob) as tar:
        for path, b in records:
            f = tarfile.TarInfo(path)
            f.size = len(b)
            tar.addfile(f, BytesIO(b))
    return blob.getvalue()


def test_registration_bytes():
    good = [(source.PROTOCOL, b"fixed\r\n"), ("scripts/one.py", b"done\r\n")]
    expected = {p:source.reg.sha(data) for p, data in good}
    assert source.compare(archive(good), expected) == 2
    for records in (good[:1], good + good, good + [("pde_wm/new.py",b"1")],
                    [good[0],("scripts/one.py",b"done\n")]):
        with pytest.raises(ValueError):
            source.compare(archive(records), expected)
