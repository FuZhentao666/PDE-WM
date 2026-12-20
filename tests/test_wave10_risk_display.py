"""Presentation is exercised without evaluating any unsealed task."""
import json
import pytest
from paper.wave10.review import risk_display as d


def fake():
    entries = {}
    gold = {}
    estimates = {}
    def put(name, key, **r):
        entries.setdefault(name,{})[key] = {k:str(v) for k,v in r.items()}
    for j, (tag,*_) in enumerate(d.TESTS):
        put("decisions",(tag,),index=j+1,k=32,n=32,adjusted=8/2**32,reject=1,invalid=0,
            family_lo=.81,family_hi=1.)
        gold[tag] = dict(wins=32, adjusted=8/2**32,reject=True,unusable=0,margins={})
    for env in d.TASKS:
        q = dict(gain=-1.,gain_lo=-2.,gain_hi=1.,paid=101.,zero=100.,gap=1.,tail=-3.,alarm=0,
                 invalid=0,blocks=32,losses=9,nonzero=.5,effort=3.)
        for h in ("20","50","100","200","500"):
            for name,*_ in d.METHODS:
                put("methods",(env,"comparison",name,"base",h),n=2048,method=name,**q)
                if name!="zero":
                    put("costs",(env,name),choose_p95_ms="" if name=="C_checked" else .8)
            for kind in ("checked","raw"):
                for v,*_ in d.CONDITIONS:
                    put("methods",(env,"physical",kind,v,h),n=8192,method=kind,**q)
                    for k in ("gain","zero","gap","tail","invalid"):
                        estimates["/".join((env,kind,v,k))] = dict(mean=q[k])
            for level in ("low","wide","fine"):
                put("grid_outcomes",(env,level,h),n=128,blocks=32,condition="axis",base=0,changed=5,
                    gain_shift=5.,gain_shift_lo=4.,gain_shift_hi=6.,invalid=0)
                for tag in ("base","axis","gain_change"):
                    put("grid_signs",(env,"low",level,tag),n=128,sign_flip=3,invalid=0)
    for i, (env, kind, t) in enumerate(d.TARGETS,3):
        for s, v in (("core",5),("unseen",2)):
            pulse = t=="d50"
            head="temporal" if pulse else "projected"
            put("forecasts",(env,kind,t,s,"all",head),n=8192*v,brier=.11,mae=.11,base_rate=.3,
                auroc=.9,conditional_auc="",auprc=.8,ece=.02)
            lab="mae" if pulse else "brier"
            values=dict(model=.11,reference=.21,improvement=.1,improvement_lo=.01,improvement_hi=.2,margin=.09)
            put("forecast_pairs",(env,kind,t,s,head,"best_four"),blocks=32,**{lab+"_"+k:y for k,y in values.items()})
            m=s+("_mae_above_2pct" if pulse else "_brier_above_002")
            gold[d.TESTS[i][0]]["margins"][m]=dict(mean=.09)
    return entries, dict(primary=gold,estimates=estimates)


def test_displays_and_disagreement(tmp_path,monkeypatch):
    items, ref = fake()
    monkeypatch.setattr(d,"index",lambda root, file, keys:items[file])
    (tmp_path/"inference.json").write_text(json.dumps(ref))
    for en in (False, True):
        rows=d.render(tmp_path,en)
        assert [len(stage.splitlines()) for stage in rows.values()]==[8,14,30,10,6]
        assert ("textemdash" if en else "无定义") in rows["forecast"]
        assert ("Joint, C" if en else "C 联合") in rows["control"]
    items["methods"]["turb","physical","checked","base","500"]["gain"]=".13"
    with pytest.raises(ValueError,match="mismatch"):
        d.render(tmp_path)


def test_duplicate_and_unavailable(tmp_path):
    (tmp_path/"decisions.csv").write_text("test,k\na,23\na,24\n")
    with pytest.raises(ValueError,match="duplicate"):
        d.index(tmp_path,"decisions","test")
    with pytest.raises(ValueError,match="interval without"):
        d.interval(dict(gain="",gain_lo=0,gain_hi=1),"gain")
