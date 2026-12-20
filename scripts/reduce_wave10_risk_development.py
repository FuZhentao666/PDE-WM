"""Offline summaries of released development panels. No access to a confirmation directory."""
import argparse
from pathlib import Path
from pde_wm.wave10_risk_io import ROOT,entries
from pde_wm.wave10_risk_summary import reduce_panel,TRAIN_REVISION

MODES="53008f6fc3e13aa5abd7fc24dd80b7c4ad2d479a"
PHASE="284780ee99c903f0328e482cc15353dbd5797956"
PANEL={"phase":("v5",PHASE,True),"phasefine":("v5",PHASE,False),"transportfit":("v5",PHASE,True),
       "factors":("v2b",TRAIN_REVISION,True),"refine":("v2b",TRAIN_REVISION,False),
       "modes":("v4",MODES,True),"fieldmodes":("v4",MODES,False)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=tuple(PANEL))
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    group=args.group
    version,rev,forecast=PANEL[group]
    jobs=entries(ROOT/version/group,rev)
    reduce_panel(jobs,args.out,group,forecast)


if __name__=="__main__":
    main()
