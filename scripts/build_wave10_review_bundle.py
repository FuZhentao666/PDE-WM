"""Prepare the four offline packets and verify their shared intervention assignments."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper.wave10.review import audit, verify
from scripts import build_wave10_supplement as main
from scripts.wave10_review_storage import write_packet


def generate(results, folder, workers):
    from scripts import build_wave10_input_packet as inputs, build_wave10_example as example
    from scripts import build_wave10_crossing_packet as crossing
    inputs.packet(inputs.references(results), folder/"inputs.zip")
    example.build(folder/"example.zip")
    main.build(results, folder/"supplement.zip")
    crossing.build(results/"wave10_archive", folder/"crossing.zip", workers=workers, stats_only=True)


def inspect_text(folder):
    for name in verify.PACKS:
        with ZipFile(folder/name) as z:
            names = z.namelist()
            if name == "example.zip":
                from scripts import build_wave10_example as example
                canonical = example.sources()
                audit.need(sorted(names)==sorted(canonical) and all(z.read(k)==v for k,v in canonical.items()),
                           "Incorrect CPU example sources")
                continue
            if name == "supplement.zip":
                expected = (*audit.STATIC, "manifest.json", *(k+"-audit.zip" for k in audit.PACKETS))
            else:
                expected = {
                    "crossing.zip": ("README.md", "inventory.json", "trials.zip", "interventions.csv", "crossing.py"),
                    "inputs.zip": ("README.md", "inputs.json", "regenerate.py", "precision.py"),
                }[name]
            audit.need(sorted(names) == sorted(expected), "Unexpected files in "+name)
            for k in names:
                if k.endswith((".py", ".md", ".json", ".csv")):
                    body = z.read(k)
                    audit.need(body == main.clean_text(k, body), "Text format changed "+k)
                    if k.endswith(".py") and k != "regenerate.py":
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
        inspect_text(folder)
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
