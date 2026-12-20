"""Prepare the four offline packets and verify their shared intervention assignments."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper.wave10.review import audit, verify
from scripts import build_wave10_supplement as main, check_wave10_refit_inputs as jets
from scripts.wave10_review_storage import write_packet


def generate(results, folder, workers):
    from scripts import build_wave10_input_packet as inputs, build_wave10_example as example
    from scripts import build_wave10_crossing_packet as crossing
    inputs.packet(inputs.references(results), folder/"inputs.zip", jets.checked(results/"wave10_archive"))
    example.build(folder/"example.zip")
    main.build(results, folder/"supplement.zip")
    crossing.build(results/"wave10_archive", folder/"crossing.zip", workers=workers, stats_only=True)


def check_optional(name, archive, results):
    """Bind both optional exercises even when the outer builder reuses existing files."""
    from scripts import build_wave10_example as example, build_wave10_input_packet as inputs
    if name == "example.zip":
        expected = example.sources()
    elif name == "inputs.zip":
        expected = inputs.sources(inputs.references(results), jets.checked(results/"wave10_archive"))
    else:
        raise ValueError("Unexpected optional archive")
    audit.need(sorted(archive.namelist()) == sorted(expected)
               and all(archive.read(k) == v for k,v in expected.items()), "Stale contents of "+name)


def inspect_text(folder, results):
    for name in verify.PACKS:
        with ZipFile(folder/name) as z:
            names = z.namelist()
            audit.need(not z.comment and all(not e.comment and not e.extra for e in z.infolist()),
                       "Unexpected metadata in "+name)
            if name in ("example.zip", "inputs.zip"):
                check_optional(name, z, results)
                continue
            if name == "supplement.zip":
                expected = (*audit.STATIC, "manifest.json", *(k+"-audit.zip" for k in audit.PACKETS))
            else:
                audit.need(name == "crossing.zip", "Unrecognized archive")
                expected = ("README.md", "inventory.json", "trials.zip", "interventions.csv", "crossing.py")
                audit.need(audit.digest(results/"wave10_archive/crossing/trials.zip")
                           == sha256(z.read("trials.zip")).hexdigest(),
                           "Physical intervention data changed")
            audit.need(sorted(names) == sorted(expected), "Unexpected files in "+name)
            for k in names:
                if k.endswith((".py", ".md", ".json", ".csv")):
                    body = z.read(k)
                    audit.need(body == main.clean_text(k, body), "Text format changed "+k)
                    if k.endswith(".py"):
                        audit.need(body == main.clean_text(k, (main.SOURCE/k).read_bytes()), "Outdated "+k)
    with TemporaryDirectory() as d:
        temp = Path(d)
        verify.unpack(folder/"supplement.zip", temp/"core")
        for tag in audit.inventory(temp/"core"):
            main.member(temp/"core", tag)


def build(results, out, workers=1, existing=None):
    out = out.resolve()
    out.parent.mkdir(exist_ok=True, parents=True)
    audit.need(out.name not in verify.FILES and out.suffix == ".zip", "Choose a different bundle name")
    with TemporaryDirectory(dir=out.parent) as d:
        work = Path(d)
        folder = work/"contents"
        folder.mkdir()
        if existing:
            for pack in verify.PACKS:
                shutil.copyfile(existing/pack, folder/pack)
        else:
            generate(results, folder, workers)
        inspect_text(folder, results)
        for name, source in (("README.md", "GUIDE.md"), ("verify.py", "verify.py")):
            (folder/name).write_bytes(main.clean_text(name, (main.SOURCE/source).read_bytes()))
        (folder/"SHA256SUMS").write_bytes(verify.checksums(folder))
        dest = work/"packed.zip"
        write_packet(folder, dest)
        start = work/"start"
        verify.unpack(dest, start)
        subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", start/"verify.py", "--out", work/"verified",
                        "--workers", str(workers)], cwd=start, check=True)
        dest.replace(out)
    print(out.name, out.stat().st_size, audit.digest(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT/"results")
    p.add_argument("--out", type=Path, default=ROOT/"output/review/review-materials.zip")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--existing", type=Path, help="Recheck four existing packets in this directory")
    a = p.parse_args()
    build(a.results, a.out, a.workers, a.existing)
