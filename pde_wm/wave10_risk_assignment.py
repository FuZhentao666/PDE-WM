"""Fresh-bank specifications. No simulator execution or result access at import."""
from pde_wm.wave10_risk_io import ROOT
from pde_wm import wave10_risk_refit as refit
from pde_wm import wave10_risk_control as control
from pde_wm import wave10_risk_sensor as sensor
from scripts.audit_wave10_risk_inputs import schedule

N=256
BLOCKS=32
H=500
DATES=(20,50,250)
TASKS=("turb","jets")
TRAINING=ROOT/"data10"
VERSION="v10"
VARIANTS=("base","weaker","phase_hold","amp_hold","phase_slow","mix_shift","mix_hidden")
UNSEEN=("mix_shift","mix_hidden")
PLANNERS=("menu_zero_4","menu_riccati_4","menu_value_4","pulse_zero_4","joint_zero_4",
          "field_zero_4","fieldpulse_zero_4","fieldjoint_zero_4")
JOBS=("deposit","retrain","examine")


def training(row,phase):
    """Fresh original data splits, identification and controller refit per block."""
    assert phase in ("prepare","fit")
    return dict(stage="refit",phase=phase,env=row["env"],training=TRAINING.as_posix(),
                ds=row["ds"],seed=row["seed"],bank_size=64,shards=8,teacher_n=256,
                teacher_horizon=192,updates=800,role=row["role"],block=row["block"],
                backend="cpu" if phase=="prepare" else "cuda")


def base(row):
    return dict(stage="labels",env=row["env"],fit=row["block"],initial=row["initial"],noise=row["noise"],
                scheme="low",n=N,bank_n=N,horizon=H,bank_horizon=H,periods=list(DATES),variant="base",
                policy="veto",proposal="contrast",refit=[row["ds"],row["seed"]],
                role=row["role"],training=TRAINING.as_posix())


def condition(row,name):
    c=dict(base(row),variant=name)
    if name in UNSEEN:
        c.update(shift=[11,13])
    return c


def jump(c,scheme="low"):
    d={k:v for k,v in c.items() if k not in ("periods","policy")}
    return dict(d,stage="jump",scheme=scheme,horizon=20,n=N if scheme=="low" else 16)


def plan(c,proposal="contrast"):
    w=sensor.controls(c)
    return dict(w,proposal=proposal,n=64,arms=list(PLANNERS) if proposal=="contrast" else
                ["raw","joint_zero_4"] if proposal=="state" else ["raw"],
                models=control.MODELS.as_posix())


def refinement(c,scheme):
    # Primary low-grid data already stored in the full paired panel.
    return dict(c,scheme=scheme,n=4,periods=[20,50])


def inventory(row):
    c=base(row)
    for name in VARIANTS:
        yield condition(row,name)
        yield sensor.controls(condition(row,name))
    for proposal in ("contrast","state","direct","fir"):
        yield plan(c,proposal)
    for scheme in ("low","fine"):
        yield jump(c,scheme)
    for name in ("base","weaker" if c["env"]=="turb" else "phase_hold"):
        for scheme in ("wide","fine"):
            yield refinement(condition(row,name),scheme)


def pilots():
    for j,t in enumerate(refit.config("fittrial")):
        r=dict(env=t["env"],ds=t["ds"],seed=t["seed"],initial=489204379+j*1000003,
               noise=509204423+j*1000003,block=0,role="development")
        c=dict(base(r),training=t["training"])
        # No new combination or new sensor placement enters development.
        yield dict(c,variant="phase_slow",horizon=50,periods=[20,50])
        yield dict(sensor.controls(c),horizon=50)
        yield jump(c)
        yield jump(c,"fine")
        yield dict(plan(c),horizon=50,arms=[s for s in PLANNERS if s!="fieldpulse_zero_4"])
        yield dict(plan(c,"state"),horizon=50)
        yield dict(refinement(c,"fine"),horizon=50)


def config(group):
    if group in ("fieldtrial","fieldpulse"):
        return [dict(c,arms=["fieldpulse_zero_4"]) for c in
                control.config("planningtrial" if group=="fieldtrial" else "planning")]
    if group=="bankload":
        # Reuse the development holdout observer, earlier bank trial and known regimes.
        return [dict(c,variant=v,horizon=H,periods=list(DATES)) for c in pilots()
                if c["stage"]=="labels" and c["scheme"]=="low"
                for v in ("base","weaker" if c["env"]=="turb" else "phase_hold")]
    if group=="banktrial":
        return list(pilots())
    assert group in JOBS
    plans=schedule(BLOCKS)
    if group!="examine":
        phase="prepare" if group=="deposit" else "fit"
        return [training(row,phase) for row in plans]
    # Run long batches first. Rotate fit order deterministically within each stratum.
    jobs=[c for row in plans for c in inventory(row)]
    from pde_wm.wave10_risk_io import digest
    def order(c):
        stage=c["stage"]
        factor={"low":1.,"wide":4.,"fine":8.}[c["scheme"]]
        scale=4. if c["env"]=="turb" else 1.
        if stage=="labels":
            steps=3*H+5*sum(H-t+1 for t in c["periods"])-2*len(c["periods"])
        elif stage=="jump":
            steps=88
        else:
            steps=H*(1+len(c["arms"]))
        return -scale*factor*c["n"]*steps,digest(c)
    return sorted(jobs,key=order)
