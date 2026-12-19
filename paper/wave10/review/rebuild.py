"""Build the anonymous paper from the self-contained TeX inputs and the conference style."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import which
from subprocess import run
from tempfile import TemporaryDirectory
from zipfile import ZipFile

STYLE="c0e73471172b87e63511fb402efa7aa705fe485942c206648d670304a63d8f31"
NEEDED=("algorithm.sty","algorithmic.sty","fancyhdr.sty","icml2027.bst","icml2027.sty")


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("style",type=Path,help="Unmodified icml2027.zip")
    ap.add_argument("--out",type=Path,default=Path("recompiled.pdf"))
    args=ap.parse_args()
    src=Path(__file__).resolve().parent
    if args.out.exists():
        ap.error("Choose a new output file")
    if sha256(args.style.read_bytes()).hexdigest()!=STYLE:
        ap.error("The style archive differs from the version in README.md")
    engine=which("tectonic")
    if not engine:
        ap.error("Tectonic is required")
    with TemporaryDirectory() as work:
        work=Path(work)
        for line in (src/"SHA256SUMS").read_text(encoding="ascii").splitlines():
            digest,name=line.split("  ")
            if Path(name).name!=name or name in (".",".."):
                raise ValueError("Unexpected file name")
            data=(src/name).read_bytes()
            if sha256(data).hexdigest()!=digest:
                raise ValueError("Changed source "+name)
            if name.endswith((".tex",".bib",".pdf")):
                (work/name).write_bytes(data)
        with ZipFile(args.style) as archive:
            for name in NEEDED:
                (work/name).write_bytes(archive.read(name))
        run([engine,"paper.tex"],cwd=work,check=True)
        with args.out.open("xb") as dst:
            dst.write((work/"paper.pdf").read_bytes())
        print("Built",args.out)


if __name__=="__main__":
    main()
