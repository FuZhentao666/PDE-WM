"""Isolated risk study. One logged subprocess per GPU with immutable source and attempt receipts."""
import argparse,datetime,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path

SRC=Path(__file__).resolve().parents[1]
BASE=Path("outputs/wave10_risk")
def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()

def save(p,x):
    file=p.with_suffix(".part."+str(os.getpid()))
    file.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n")
    file.replace(p)

def tree_jobs(group):
    begin=310113001
    noise=320117001
    default=dict(stage="tree",env="turb",n=16,horizon=20,scheme="low",initial=begin,noise=noise,
                 fit=0,proposal="contrast",policy="veto",variant="base")
    if group=="smoke":
        mods=[{},dict(policy="zero"),dict(env="jets"),dict(proposal="direct"),
              dict(proposal="fir"),dict(proposal="oracle"),dict(policy="raw")]
    elif group=="exact":
        default.update(n=2,horizon=500,initial=begin+212,noise=noise+212)
        mods=[{},dict(policy="raw"),dict(variant="damping"),dict(variant="hold"),
              dict(proposal="direct"),dict(env="jets"),dict(variant="weaker"),dict(variant="weak_transport"),
              dict(variant="layout"),dict(proposal="fir"),dict(env="jets",policy="raw")]
    else:
        raise ValueError(group)
    return [dict(default,**x) for x in mods]


def read(p):
    return json.loads(p.read_bytes())

def worker(folder):
    c=read(folder.parent/"config.json")
    label=folder.parent.name
    if c.get("training"):
        dest=Path(c["training"])
        assert dest.parent==BASE and dest.name not in ("src","logs","checks","estimators")
        os.environ.update(WAVE10_OUTPUT=str(dest),WAVE10_DATA=str(dest/"data"))
    if (c.get("role")=="confirmation" or folder.parent.parent.parent.name=="v10" or
            Path(c.get("training","")).name=="data10"):
        from scripts.register_wave10_risk import authorize_worker
        authorize_worker(folder,c)
    t=time.monotonic()
    status=dict(start=utc(),pid=os.getpid(),card=os.environ.get("RISK_SLOT",os.environ.get("HIP_VISIBLE_DEVICES")),
                git=os.environ["RISK_COMMIT"],configuration=digest(c),job=label,attempt=folder.name,
                parent_pid=os.getppid(),state="running")
    save(folder/"status.json",status)
    try:
        import torch
        from pde_wm.wave10.common import sha
        torch.set_num_threads(1)
        cpu=c.get("backend","cuda")=="cpu"
        if not cpu:
            assert torch.cuda.device_count()==1
        status.update(device="cpu" if cpu else torch.cuda.get_device_name(),version=torch.__version__,
                      precision="double solver",executor=sha(Path(__file__)))
        if c["stage"]=="tree":
            from pde_wm.wave10_risk_tree import execute
        elif c["stage"]=="labels":
            from pde_wm.wave10_risk_panels import execute
        elif c["stage"]=="direction":
            from pde_wm.wave10_risk_direction import execute
        elif c["stage"]=="crossmodel":
            from pde_wm.wave10_risk_crossmodel import execute
        elif c["stage"]=="riccheck":
            from pde_wm.wave10_risk_riccheck import execute
        elif c["stage"]=="history":
            from pde_wm.wave10_risk_history import execute
        elif c["stage"]=="control":
            from pde_wm.wave10_risk_control import execute
        elif c["stage"]=="coverage":
            from pde_wm.wave10_risk_coverage import execute
        elif c["stage"]=="jump":
            from pde_wm.wave10_risk_jump import execute
        elif c["stage"]=="refit":
            from pde_wm.wave10_risk_refit import execute
            status.update(precision="original training protocol")
        elif c["stage"]=="ks":
            from pde_wm.wave10_risk_ks import execute
        elif c["stage"]=="oracle":
            from pde_wm.wave10_risk_oracle import execute
        else:
            raise ValueError("Unsupported job type")
        print("start",label,utc(),flush=True)
        result,meta=execute(c,device="cpu" if cpu else "cuda")
        if not cpu:
            torch.cuda.synchronize()
        if c.get("role")=="confirmation":
            from scripts.register_wave10_risk import job_check
            job_check(c,meta)
        torch.save(result,folder/"records.pt")
        save(folder/"summary.json",meta)
        status.update(state="complete",records=sha(folder/"records.pt"),summary=sha(folder/"summary.json"),
                      peak_bytes=0 if cpu else torch.cuda.max_memory_allocated(),
                      peak_reserved=0 if cpu else torch.cuda.max_memory_reserved())
    except BaseException as exc:
        status.update(state="failed",error=str(exc)[:1200],type=type(exc).__name__)
        traceback.print_exc()
        raise
    finally:
        status.update(end=utc(),seconds=time.monotonic()-t)
        save(folder/"status.json",status)
        print(status["state"],round(status["seconds"],2),flush=True)


def roster(group):
    if group in ("smoke","exact"):
        return tree_jobs(group)
    if group in ("dirtrial","direction"):
        from pde_wm.wave10_risk_direction import config
        return config(group)
    if group in ("modeltrial","crossmodel"):
        from pde_wm.wave10_risk_crossmodel import config
        return config(group)
    if group in ("rictrial","riccheck"):
        from pde_wm.wave10_risk_riccheck import config
        return config(group)
    if group in ("fieldtrial","fieldpulse","banktrial","bankload","deposit","retrain","examine"):
        from pde_wm.wave10_risk_assignment import config
        return config(group)
    if group in ("senstrain","sensx"):
        from pde_wm.wave10_risk_sensor import config
        return config(group)
    if group in ("histtrial","history"):
        from pde_wm.wave10_risk_history import config
        return config(group)
    if group in ("covtrial","coverage"):
        from pde_wm.wave10_risk_coverage import config
        return config(group)
    if group in ("jumptrial","jump","jumpfine"):
        from pde_wm.wave10_risk_jump import config
        return config(group)
    if group in ("phasetrial","phase","phasefine","transportfit"):
        from pde_wm.wave10_risk_phase import config
        return config(group)
    if group in ("modepilot","modes","fieldmodes"):
        from pde_wm.wave10_risk_modes import config
        return config(group)
    if group in ("preparetrial","fittrial"):
        from pde_wm.wave10_risk_refit import config
        return config(group)
    if group in ("kstrial","ksdev","cgtrial","cgdev"):
        from pde_wm.wave10_risk_ks import config
        return [c for c in config("ks"+group[2:]) if (c["backend"]=="cpu")==group.startswith("cg")]
    if group in ("planningtrial","planning","references","gatetrial","tune","gates"):
        from pde_wm.wave10_risk_control import config
    elif group in ("oracle","otrial"):
        from pde_wm.wave10_risk_oracle import config
    else:
        from pde_wm.wave10_risk_panels import config
    return config(group)


def launch(group,cards,root,retry=False):
    from pde_wm.wave10_risk_io import success
    token=None
    jobs=json.loads(json.dumps(roster(group),allow_nan=False))
    assert len(jobs)==len({digest(c) for c in jobs})
    if any(c.get("role")=="confirmation" for c in jobs):
        from scripts.register_wave10_risk import guard
        token=guard(root,group,jobs)
    else:
        assert root.parent.name!="v10"
    kinds={c.get("backend","cuda") for c in jobs}
    assert len(kinds)==1 and kinds.issubset({"cpu","cuda"})
    cpu="cpu" in kinds
    assert all((slot<0)==cpu for slot in cards)
    commit=os.environ["RISK_COMMIT"]
    plan=dict(group=group,git=commit,jobs=jobs)
    root.mkdir(exist_ok=True,parents=True)
    if (root/"plan.json").exists():
        assert read(root/"plan.json")==plan
    else:
        save(root/"plan.json",plan)
    todo=[]
    for i,c in enumerate(jobs):
        label=f"{group}_{i:04d}_{digest(c)[:10]}"
        path=root/label
        path.mkdir(exist_ok=True)
        if not (path/"config.json").exists():
            save(path/"config.json",c)
        assert read(path/"config.json")==c
        tries=sorted(path.glob("attempt_*"))
        if tries:
            last=tries[-1]/"status.json"
            if success(tries[-1],strict=token is not None):
                continue
            assert retry, "Incomplete previous attempt"
            if last.exists() and read(last)["state"]=="running":
                assert not Path("/proc",str(read(last)["pid"])).is_dir()
        todo.append(path/f"attempt_{len(tries):03d}")
    running={}
    fail=[]
    while todo or running:
        for card in cards:
            if card in running:
                proc,dest=running[card]
                if proc.poll() is None:
                    if time.time()-(dest/"run.log").stat().st_mtime>1800:
                        print("watch",card,dest.name,utc(),flush=True)
                    continue
                save(dest/"parent_exit.json",dict(code=proc.returncode,pid=proc.pid,end=utc()))
                print("exit",card,dest.parent.name,proc.returncode,utc(),flush=True)
                del running[card]
                if proc.returncode:
                    fail.append(dest.parent.name)
                    save(dest/"abnormal.json",dict(code=proc.returncode,pid=proc.pid,end=utc()))
            if not todo or fail:
                continue
            dest=todo.pop(0)
            dest.mkdir()
            env=dict(os.environ)
            for key in ("CUDA_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES"):
                env.pop(key,None)
            env["RISK_SLOT"]=str(card)
            if token is not None:
                env.update(RISK_ADMISSION=token,RISK_PARENT=str(os.getpid()))
            if cpu:
                env.update(HIP_VISIBLE_DEVICES="-1",ROCR_VISIBLE_DEVICES="-1",CUDA_VISIBLE_DEVICES="")
            else:
                env["HIP_VISIBLE_DEVICES"]=str(card)
            command=[sys.executable,"-u",str(Path(__file__).resolve()),"--worker",str(dest)]
            with (dest/"run.log").open("xb") as f:
                child=subprocess.Popen(command,env=env,stdout=f,stderr=subprocess.STDOUT)
            save(dest/"launch.json",dict(command=command,pid=child.pid,gpu=card,time=utc(),git=commit))
            running[card]=child,dest
            print("started",card,dest.parent.name,child.pid,utc(),flush=True)
        if fail and not running:
            break
        if running:
            time.sleep(2)
    if fail:
        raise RuntimeError(fail)
    print("Successfully closed",group,len(jobs),utc(),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker",type=Path)
    cli.add_argument("--group")
    cli.add_argument("--cards",type=int,nargs="+")
    cli.add_argument("--version",default="v1")
    cli.add_argument("--retry",action="store_true")
    args=cli.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        assert args.group and args.cards and len(set(args.cards))==len(args.cards)
        launch(args.group,args.cards,BASE/args.version/args.group,args.retry)
