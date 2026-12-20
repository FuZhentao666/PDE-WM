"""Recover the registered source bytes from a local Git clone, without checking it out."""
import argparse
from io import BytesIO
from pathlib import Path
import subprocess
import tarfile

from paper.wave10.review import risk_registration as reg


ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results" / "wave10_risk" / "registration"
PROTOCOL = "docs/WAVE10_RISK_PREREGISTRATION.md"
PREFIXES = ("pde_wm/", "scripts/", "paper/wave10/review/")


def compare(payload, expected):
    """Require exact byte identity, including CRLF, before handing out the archive."""
    found = set()
    with tarfile.open(fileobj=BytesIO(payload), mode="r:") as data:
        for member in data:
            key = member.name
            if key == PROTOCOL or key.startswith(PREFIXES) and key.endswith(".py"):
                reg.need(member.isfile() and key in expected and key not in found, "unexpected "+key)
                reg.need(reg.sha(data.extractfile(member).read()) == expected[key], "changed "+key)
                found.add(key)
    reg.need(found == set(expected), "incomplete source")
    return len(found)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, help="optional new .tar file, contains the original source tree")
    args = cli.parse_args()
    lock = reg.checked(FOLDER/"lock.json", reg.LOCK)
    reg.need(lock["revision"] == reg.REV, "unexpected source version")
    expected = reg.checked(FOLDER/"sources.json", lock["sources"])["files"]
    reg.need(expected[PROTOCOL] == lock["protocol"] and len(expected) == 435, "source inventory")
    cmd = ["git", "-c", "core.autocrlf=true", "archive", "--format=tar", reg.REV,
           "pde_wm", "scripts", "paper/wave10/review", "docs", "tests"]
    payload = subprocess.check_output(cmd, cwd=ROOT)
    n = compare(payload, expected)
    print("Matched", n, "registered files with git -c core.autocrlf=true archive", reg.REV)
    if args.out:
        with args.out.open("xb") as out:
            out.write(payload)
        print(args.out)


if __name__ == "__main__":
    main()
