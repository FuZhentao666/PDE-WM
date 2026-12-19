"""Synthetic panel checks for the registered feedback figures."""
import math
import numpy as np
import pytest

from scripts import plot_wave10_return as plot


def tables():
    from scripts.summarize_wave10_return import pairs,study
    groups,delta,tests,votes=[],[],[],[]
    for e in plot.FLOWS:
        for h in (20,50,100,200,500):
            for stage in ("utility","stress","refine"):
                def gain(k):
                    return 1.25 if k=="W_g90" else -.3 if k!="zero" else 0.
                for k in study.keys(stage):
                    x=gain(k)
                    groups.append(dict(env=e,h=str(h),stage=stage,arm=k,starts="8192",batches="32",
                                       gain=x,gain_lo=x-.1,gain_hi=x+.1,
                                       excess=.5,excess_lo=.1,excess_hi=.9))
                for k,o in dict.fromkeys(pairs(stage)):
                    x=gain(k)-gain(o)
                    delta.append(dict(env=e,h=str(h),stage=stage,arm=k,other=o,starts="8192",batches="32",
                                      gain=x,gain_lo=x-.1,gain_hi=x+.1,missing=0.))
        for i,(k,_) in enumerate(plot.FEEDBACK):
            tests.append(dict(env=e,index=i+1,event=k,n=32,wins=24+i,
                              reject=int(i>=1),pooled_reject=int(i>=2)))
        for block in range(32):
            votes.append(dict(env=e,train_ds=str(511013+137*block),
                              **{k:int(block<24+i) for i,(k,_) in enumerate(plot.FEEDBACK)}))
    return groups,delta,tests,votes


def test_order_and_missing():
    g,d,t,v=tables()
    mat,counts,x=plot.check(g[::-1],d,t[::-1],v[::-1])
    assert np.all(mat==50) and counts[:,1].tolist()==list(range(24,32))
    assert x[1,0,0]==pytest.approx(1.25) and np.allclose(x[0,1:,0],1.55)
    assert len({plot.name(k) for k in plot.PAIRS})==26
    assert [plot.display(y) for y in (0,100/8192,100-100/8192,100)]==["0","<0.1",">99.9","100"]
    a=next(r for r in g if r["arm"]=="F_history_25" and r["env"]=="jets" and r["h"]=="500")
    b=next(r for r in d if r["other"]==a["arm"] and r["arm"]=="W_g90" and
           r["env"]==a["env"] and r["h"]=="500")
    for row in (a,b):
        row.update(gain="",gain_lo="",gain_hi="")
    b["missing"]=1/8192
    assert math.isnan(plot.check(g,d,t,v)[2][0,plot.PAIRS.index(a["arm"]),0])
    b["missing"]=0.
    with pytest.raises(ValueError,match="Mismatched"):
        plot.check(g,d,t,v)


def test_no_silent_label_swaps_or_partial_intervals():
    g,d,t,v=tables()
    with pytest.raises(ValueError,match="Missing feedback"):
        plot.check(g,d[:-1],t,v)
    v[0]["positive_w90"]=0
    with pytest.raises(ValueError,match="ballots"):
        plot.check(g,d,t,v)
    with pytest.raises(ValueError,match="Partially missing"):
        plot.interval(dict(gain=.1,gain_lo=.09,gain_hi=""),"gain")
