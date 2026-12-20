"""Train once on raw branch labels, then calibrate independently after roster closure."""
import argparse
from pathlib import Path
from pde_wm.wave10_risk_heads import train, calibration

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train","calibration"))
    p.add_argument("--root", type=Path,required=True)
    a=p.parse_args()
    (train if a.stage=="train" else calibration)(a.root)
