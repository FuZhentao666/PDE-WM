"""Stable file ordering, timestamps, permissions and OS fields for offline review archives."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np


def entry(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./-]*",name) or "/" in name or ".." in name:
        raise ValueError("Only simple file names belong in a review packet")
    info=ZipInfo(name,(2000,1,1,0,0,0))
    info.create_system=3
    info.external_attr=0o100644<<16
    info.compress_type=ZIP_DEFLATED
    return info


def write_arrays(file,arrays):
    with ZipFile(file,"w") as stream:
        for name in sorted(arrays):
            buf=BytesIO()
            np.lib.format.write_array(buf,np.asarray(arrays[name]),allow_pickle=False,version=(1,0))
            stream.writestr(entry(name+".npy"),buf.getvalue())


def write_packet(folder,file):
    with ZipFile(file,"w") as stream:
        for path in sorted(Path(folder).iterdir(),key=lambda p:p.name):
            if not path.is_file() or path.is_symlink():
                raise ValueError("Unexpected directory or symlink")
            stream.writestr(entry(path.name),path.read_bytes())
