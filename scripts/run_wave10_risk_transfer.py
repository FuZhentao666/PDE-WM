"""Isolated CPU development runs with the Wave-10 receipt format and immutable dependency manifests."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue,Empty
from threading import Event,Lock
import argparse
import os
import re
import subprocess
import sys
import time
import traceback

from scripts.run_wave10_risk import save,utc,read,digest,BASE


def study(version):
    if version=="g30":
        from pde_wm import wave10_exchange_supply
        return wave10_exchange_supply,wave10_exchange_supply.LABEL
    if version=="star31":
        from pde_wm import wave10_risk_star
        return wave10_risk_star,wave10_risk_star.LABEL
    if version=="swap29":
        from pde_wm import wave10_risk_swap
        return wave10_risk_swap,wave10_risk_swap.LABEL
    if version=="patch28":
        from pde_wm import wave10_risk_refine
        return wave10_risk_refine,wave10_risk_refine.LABEL
    if version=="patch27":
        from pde_wm import wave10_risk_patch
        return wave10_risk_patch,wave10_risk_patch.LABEL
    if version=="cube26":
        from pde_wm import wave10_risk_cube
        return wave10_risk_cube,wave10_risk_cube.LABEL
    if version=="two25":
        from pde_wm import wave10_risk_two
        return wave10_risk_two,wave10_risk_two.LABEL
    if version=="renew24":
        from pde_wm import wave10_risk_renew
        return wave10_risk_renew,wave10_risk_renew.LABEL
    if version=="last23":
        from pde_wm import wave10_risk_last
        return wave10_risk_last,wave10_risk_last.LABEL
    if version=="rec22":
        from paper.wave10.review import risk_reveal_flux
        return risk_reveal_flux,"reveal_grid_development"
    if version in ("reveal20","reveal21"):
        from pde_wm import wave10_risk_reveal
        return wave10_risk_reveal,"reveal_development"
    if version=="angle19":
        from pde_wm import wave10_risk_angle
        return wave10_risk_angle,"angle_development"
    if version=="tail18":
        from pde_wm import wave10_risk_tail
        return wave10_risk_tail,"tail_development"
    if version=="scan17":
        from pde_wm import wave10_risk_scan
        return wave10_risk_scan,"scan_development"
    if version=="phase16":
        from paper.wave10.review import risk_one_phase
        return risk_one_phase,"phase_development"
    if version=="flux15":
        from pde_wm import wave10_risk_flux
        return wave10_risk_flux,"flux_development"
    if version=="future14":
        from pde_wm import wave10_risk_futures
        return wave10_risk_futures,"future_development"
    assert re.fullmatch(r"geo[0-9]+[a-z]?",version)
    from pde_wm import wave10_risk_transfer
    return wave10_risk_transfer,"geometry_development"


def worker(target):
    from pde_wm.wave10.common import sha
    module,role=study(target.parent.parent.parent.name)
    import torch
    torch.set_num_threads(1)
    c=read(target.parent/"config.json")
    assert c["role"]==role
    assert int(os.environ["RISK_SLOT"])<0 and os.environ["HIP_VISIBLE_DEVICES"]=="-1"
    start=time.perf_counter()
    info=dict(pid=os.getpid(),parent_pid=os.getppid(),card=os.environ["RISK_SLOT"],device="cpu",
              git=os.environ["RISK_COMMIT"],executor=sha(Path(__file__)),version=str(torch.__version__),
              precision=c["precision"],start=utc(),attempt=target.name,job=target.parent.name,
              configuration=digest(c),state="running")
    save(target/"status.json",info)
    try:
        print(info,flush=True)
        data,report=module.execute(c,target)
        torch.save(data,target/"records.pt")
        save(target/"summary.json",report)
        info.update(state="complete",records=sha(target/"records.pt"),summary=sha(target/"summary.json"))
    except BaseException as exc:
        info.update(state="failed",type=type(exc).__name__,error=str(exc)[:1600])
        traceback.print_exc()
        raise
    finally:
        info.update(end=utc(),seconds=time.perf_counter()-start)
        save(target/"status.json",info)
        print(info["state"],info["seconds"],flush=True)


def prepare(folder,group,jobs,revision,retry):
    from pde_wm.wave10_risk_io import success
    _,role=study(folder.parent.name)
    assert all(c["role"]==role for c in jobs) and folder.name==group and group.isalpha()
    assert len({digest(c) for c in jobs})==len(jobs)>0
    folder.mkdir(parents=True,exist_ok=True)
    p=folder/"plan.json"
    plan=dict(jobs=jobs,group=group,git=revision)
    if p.exists():
        assert read(p)==plan
    else:
        save(p,plan)
    todo=[]
    for j,c in enumerate(jobs):
        name=f"{group}_{j:04d}_{digest(c)[:10]}"
        path=folder/name
        path.mkdir(exist_ok=True)
        cp=path/"config.json"
        if cp.exists():
            assert read(cp)==c
        else:
            save(cp,c)
        trials=sorted(path.glob("attempt_*"))
        if trials:
            last=trials[-1]
            if success(last,True):
                continue
            assert retry,"An unfinished job needs explicit recovery"
            if (last/"launch.json").exists() and not (last/"parent_exit.json").exists():
                assert not Path("/proc",str(read(last/"launch.json")["pid"])).exists()
        todo.append(path/f"attempt_{len(trials):03d}")
    return todo


def launch(name,version,limit,retry,parent):
    module,_=study(version)
    from pde_wm.wave10_risk_io import entries
    revision=os.environ["RISK_COMMIT"]
    assert 1<=limit<=(56 if version=="g30" else 36)
    assert re.fullmatch("[0-9a-f]{40}",revision)
    assert Path(__file__).resolve().parents[1]==(BASE/"src"/revision).resolve()
    folder=BASE/version/name
    jobs=module.roster(name,parent)
    queue=Queue()
    for path in prepare(folder,name,jobs,revision,retry):
        queue.put(path)
    stop=Event()
    mutex=Lock()
    def slot(slot_id):
        env=dict(os.environ,RISK_SLOT=str(slot_id),HIP_VISIBLE_DEVICES="-1",ROCR_VISIBLE_DEVICES="-1",
                 CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
        while not stop.is_set():
            try:
                path=queue.get_nowait()
            except Empty:
                return
            path.mkdir()
            cmd=[sys.executable,"-P","-B","-u",str(Path(__file__).resolve()),"--worker",str(path)]
            with (path/"run.log").open("xb") as log:
                task=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
                save(path/"launch.json",dict(command=cmd,pid=task.pid,gpu=slot_id,time=utc(),git=revision))
                with mutex:
                    print("started",slot_id,path.parent.name,task.pid,utc(),flush=True)
                while True:
                    try:
                        code=task.wait(timeout=120)
                        break
                    except subprocess.TimeoutExpired:
                        if time.time()-(path/"run.log").stat().st_mtime>900:
                            print("watch",slot_id,path.parent.name,utc(),flush=True)
                receipt=dict(pid=task.pid,code=code,end=utc())
                save(path/"parent_exit.json",receipt)
                if code:
                    stop.set()
                    save(path/"abnormal.json",receipt)
                with mutex:
                    print("exit",slot_id,path.parent.name,code,utc(),flush=True)
    with ThreadPoolExecutor(max_workers=limit) as pool:
        list(pool.map(slot,range(-1,-limit-1,-1)))
    if stop.is_set():
        raise RuntimeError("At least one job failed. Preserve the attempts before recovery.")
    final=entries(folder,revision)
    assert len(final)==len(jobs)
    for _,_,attempts in final:
        x=attempts[-1]
        assert x["parent_exit"]["code"]==0 and x["pid"]==x["parent_exit"]["pid"]
    print("checked",name,len(final),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",type=Path)
    parser.add_argument("--version",default="geo13")
    parser.add_argument("--group")
    parser.add_argument("--parent")
    parser.add_argument("--workers",default=2,type=int)
    parser.add_argument("--retry",action="store_true")
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    if args.worker:
        worker(args.worker)
    else:
        launch(args.group,args.version,args.workers,args.retry,args.parent)
