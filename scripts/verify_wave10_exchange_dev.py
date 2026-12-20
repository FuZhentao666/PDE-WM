"""Development-only comparison with the earlier trainer and factory on the same worker."""
import sys
from tempfile import mkdtemp
from pathlib import Path
import torch
from pde_wm.wave10_risk_io import ROOT,digest,read,records
try:
    from pde_wm import wave10_exchange_fit as f
except ImportError:
    import importlib.util
    source=Path(__file__).resolve().parents[1]/"pde_wm"/"wave10_exchange_fit.py"
    spec=importlib.util.spec_from_file_location("trial_exchange",source)
    f=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(f)


def main(env,variant):
    torch.set_num_threads(1)
    root=ROOT/"geo13"
    base=ROOT/"sandbox"
    base.mkdir(parents=True,exist_ok=True)
    dest=Path(mkdtemp(dir=base,prefix=f"{env}_{variant}_replay_"))
    assert env in f.plan.TASKS and variant in f.VARS
    c=dict(f.tr.reference(env,0,variant),n=256,horizon=192,shards=8,updates=800)
    origin=f.inputs(env,c["ds"])
    streams={}
    for p in sorted((root/"signals").glob("*/config.json")):
        q=read(p)
        if (q["env"],q["fit"],q["variant"])!=(env,0,variant):
            continue
        j=q["shard"]
        path=p.parent/"attempt_000"
        x=records(path)
        info=read(path/"summary.json")
        proof,source=f.streams(*origin,j,c)
        assert proof["input_id"]==info["proof"]["source"]
        stamp=dict(configuration=digest(c),variant=variant,noise=info["noise"],shard=j,
                   operators=info["operators"],stream_id=digest(info["fields"]))
        if j==0:
            sample,meta=f.tr.generate(*source[:-1],3)
            assert f.cm.hashes(sample["header"])==stamp["operators"]
            for k,y in sample["data"].items():
                torch.testing.assert_close(y,x["data"][k][:,:y.size(1)],rtol=0.,atol=0.,equal_nan=True)
        streams[j]=dict(x,stamp=stamp)
    assert set(streams)==set(range(8))
    for name in (("base","layout") if variant=="base" else (variant,)):
        z,info=f.fit(dest,c,name,[streams[j] for j in range(8)])
        paths=[p.parent/"attempt_000" for p in (root/"models").glob("*/config.json")
               if (read(p)["env"],read(p)["fit"],read(p)["variant"])==(env,0,name)]
        assert len(paths)==1
        target=read(paths[0]/"summary.json")
        assert target["n_valid"]==info["n_valid"] and target["hashes"]==info["hashes"]
        print("reproduced",env,name,digest(info["hashes"]),flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
