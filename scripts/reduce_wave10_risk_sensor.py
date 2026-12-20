"""Whole-fit validation and transfer to unseen development observers on raw C histories."""
import argparse
from pathlib import Path
import numpy as np
from pde_wm import wave10_risk_control as control, wave10_risk_sensor as sensor
from pde_wm.wave10_risk_io import ROOT, entries
from pde_wm.wave10_risk_summary import combine, fingerprint, records, seal, ENDS
from scripts.reduce_wave10_risk_control import point


def samples(training,skip=None):
    data=[]
    for c,p,_ in training:
        if c["fit"]!=skip:
            raw=records(p)
            control.audit(c,raw)
            data.append((c,raw))
    return data


def summarize(model,c,r):
    control.audit(c,r)
    q=sensor.evaluate(model,c,r)
    a=point(r)
    np.testing.assert_array_equal(a["valid"][-1,0],q["valid"])
    np.testing.assert_allclose(a["cost"][-1,0]-a["zero"][-1,0],q["numerator"],atol=1.e-9)
    return dict(**a,**{"prefix_"+k:v for k,v in q.items()})


def reduce(rev,out,extra):
    training=entries(ROOT/"v9/senstrain",rev)
    jobs=entries(ROOT/"v9/sensx",rev) if extra else training
    models={k:sensor.fit(samples(training,k)) for k in ([None] if extra else [0,1,2])}
    result=[]
    for c,p,_ in jobs:
        key=None if extra else c["fit"]
        result.append(summarize(models[key],c,records(p)))
    seal(out,combine(result),dict(label="sensx" if extra else "senstrain",ends=ENDS,
            jobs=[fingerprint(j) for j in jobs],training=[fingerprint(j) for j in training],
            tasks=sensor.TASKS,methods=sensor.METHODS,metrics=sensor.prefix.METRICS))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--rev",required=True)
    parser.add_argument("--extra",action="store_true")
    a=parser.parse_args()
    reduce(a.rev,a.out,a.extra)
