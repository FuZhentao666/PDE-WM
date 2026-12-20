"""Verify completed arc inventories, weights, predecessor runs and proof payloads."""
import argparse
from pathlib import Path
from scripts.reduce_wave10_risk_two import export
from pde_wm import wave10_risk_patch as model

REV="f118ec0723ff05b7b925b46509b12083c46529c1"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--group",choices=["corner","rest"],required=True)
    args=p.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    export(args.out,model,"arc_"+args.group,"patch27",args.group,REV,4 if args.group=="corner" else 252)
