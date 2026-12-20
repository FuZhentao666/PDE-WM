"""Export the paired coordinate interventions after all jobs close."""
import argparse
from pathlib import Path
from scripts.reduce_wave10_risk_two import export
from pde_wm import wave10_risk_cube as model

REV="00e09d5fdef8f6e6de9db408a927a3a46a80d6c5"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    export(args.out,model,"cube","cube26","corners",REV,143)
