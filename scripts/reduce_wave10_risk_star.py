"""Export the pilots and the remaining incomplete depth probes without pooling past estimates."""
from pathlib import Path
import argparse
from scripts.reduce_wave10_risk_two import export
from pde_wm import wave10_risk_star as model

REV="e40a080368ac0e8d59779b0e01db6469d1ed3aa5"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    for stage,n,label in (("pilot",2,"star_pilot"),("stars",31,"stars")):
        export(args.out/label,model,label,"star31",stage,REV,n)
