"""Read the remaining six two-period interval refinements, only after every arc has closed."""
from pathlib import Path
import argparse
from scripts.reduce_wave10_risk_two import export
from pde_wm import wave10_risk_refine as model

REV="692b10af51b9d01bb703af14f64ea00bdf5ef804"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    export(args.out,model,"refine","patch28","refine",REV,384)
