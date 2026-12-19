"""Synthetic failure injections for the manuscript joins. No held-out paths."""
import pytest

from scripts import wave10_report_tables as t


def test_locked_table_keeps_the_two_experiments_distinct():
    from scripts.summarize_wave10_internal import primary_keys
    expected = {(e, r, t.panel(e,"contrast"), t.panel(e,r)) for e in t.FLOWS for r in t.REFS}
    assert set(primary_keys()) == expected and len(expected) == 12
    assert t.tail(25)*53 > .05 > t.tail(26)*53
    assert t.tail(26)*191 > .05 > t.tail(27)*191
    assert t.avg(["",3.]) is t.diff(2.,"") is None
    with pytest.raises(ValueError,match="nonfinite"):
        t.avg(["nan",0])
    with pytest.raises(ValueError,match="undefined"):
        t.close("",0,"invalid")


def test_singletons_and_complete_pairing():
    groups, fits = {}, {}
    for e in t.FLOWS:
        for arm in t.ARMS:
            tag = t.panel(e,arm)
            seeds = (42,) if arm in t.FIXED else t.TRAIN
            groups[tag] = dict(n=5*len(seeds)*256, physical_count=5*len(seeds),
                               mean_cost=1.,mean_zero_cost=1.,mean_gain_pct=0.,
                               negative_or_nonfinite_rate=0.,cvar10_pct=0.,worst10_pct=0.)
            for d in t.DATASETS:
                for j in seeds:
                    fits[tag,str(d),str(j)] = dict(n=256, mean_cost=1., zero_cost=1., mean_gain_pct=0.,
                                                 adverse=0., cvar10_pct=0., worst10_pct=0., physical=1)
    t.check_fits(groups,fits)
    assert len(fits) == 390
    extra = t.panel("ks","fir"),str(t.DATASETS[0]),"211"
    fits[extra] = {}
    with pytest.raises(ValueError,match="Unexpected"):
        t.check_fits(groups,fits)
    fits.pop(extra)
    fits[t.panel("jets","state"),str(t.DATASETS[0]),"211"]["zero_cost"] = 1.01
    with pytest.raises(ValueError,match="Untreated cost"):
        t.check_fits(groups,fits)


def test_ties_alarms_and_misses_never_win():
    events, measures = {}, {}
    for i,d in enumerate(t.BLOCKS):
        miss = int(i==0)
        gain = 0. if i==1 else -1. if i in (2,3,4,5) else 1.
        events[d] = dict(first=gain, failed_starts=miss, win=int(i>=6))
        measures[d] = dict(gain_pp=gain, failure_incl_zero=miss/256)
    test = dict(n=32, wins=26, with_failed_starts=1, exact_p=t.tail(26),
                bonferroni_p=53*t.tail(26), passes=1)
    def run():
        return t.votes(events, test, measures, "turb","zero")
    assert run() == (26, 23./32)
    for i in (0,1):
        r = events[t.BLOCKS[i]]
        r["win"] = 1
        with pytest.raises(ValueError,match="Vote"):
            run()
        r["win"] = 0
    corrupt = {**test, "bonferroni_p":191*t.tail(26)}
    with pytest.raises(ValueError,match="Adjusted"):
        t.votes(events, corrupt, measures, "turb", "zero")
    events.pop(t.BLOCKS[-1])
    with pytest.raises(ValueError,match="missing"):
        run()
