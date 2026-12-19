"""Build an anonymous standalone archive to recalculate the crossing interventions."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper.wave10.review import crossing as reader
from scripts import summarize_wave10_crossing as study
from scripts.build_wave10_supplement import SOURCE, clean_text
from scripts.wave10_review_storage import write_packet


def prepare(archive, dest):
    folder = archive/"crossing"
    jobs = []
    for i, (c, receipt, _) in enumerate(study.read(folder, archive/"veto")):
        jobs.append(dict(env=c["env"], scheme=c["scheme"], block=(i//2) % 32,
                         status=receipt["binding"]["status"], sha256=receipt["result"]))
    shutil.copyfile(folder/"trials.zip", dest/"trials.zip")
    for path, name in [(folder/"interventions.csv", "interventions.csv"),
                       (SOURCE/"crossing.py", "crossing.py"), (SOURCE/"CROSSING.md", "README.md")]:
        (dest/name).write_bytes(clean_text(name, path.read_bytes()))
    extra = {}
    for stem in ("truth","patterns","amplitudes"):
        with (folder/(stem+".csv")).open(encoding="utf-8-sig", newline="") as f:
            extra[stem] = list(csv.DictReader(f))
    meta = dict(jobs=jobs, cases=reader.CASES, posthoc=extra,
                sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(dest.iterdir())})
    raw = (json.dumps(meta, sort_keys=True, separators=(",", ":"))+"\n").encode()
    (dest/"inventory.json").write_bytes(clean_text("inventory.json", raw))


def build(archive, out, workers=1, stats_only=False):
    with TemporaryDirectory() as td:
        dest = Path(td)
        prepare(archive, dest)
        metrics = reader.check(dest, workers=workers, stats_only=stats_only)
        out.parent.mkdir(parents=True, exist_ok=True)
        temp = out.with_suffix(".zip.preparing")
        write_packet(dest, temp)
        with ZipFile(temp) as z:
            reader.need(z.testzip() is None and len(z.namelist()) == 5, "Damaged packet")
        temp.replace(out)
    print(out.name, out.stat().st_size, sha256(out.read_bytes()).hexdigest(), flush=True)
    return metrics


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=ROOT/"results/wave10_archive")
    cli.add_argument("--out", type=Path, default=ROOT/"output/review/crossing.zip")
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--statistics-only", action="store_true")
    cli.add_argument("--log", type=Path)
    opt = cli.parse_args()
    result = build(opt.archive, opt.out, opt.workers, opt.statistics_only)
    if opt.log:
        with opt.log.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
