"""Create numeric rows for the planning, terminal-cost and calibration comparisons."""
import argparse
import csv
import math
from pathlib import Path

ENV=("turb","jets")


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def data(src):
    def read(name):
        with (src/(name+".csv")).open(encoding="utf8",newline="") as f:
            return list(csv.DictReader(f))
    def key(row):
        return tuple(row[q] for q in ("env","panel","proposal","arm"))
    costs={}
    for x in read("costs"):
        require(key(x) not in costs,"duplicate timing")
        costs[key(x)]=x
    observed=set()
    final={}
    for x in read("methods"):
        k=key(x)
        h=int(x["h"])
        require((k,h) not in observed and h in (20,50,100,200,500),"repeated row")
        observed.add((k,h))
        require(k in costs and costs[k]["access"]==x["access"],"privilege mismatch")
        n=8 if k[1]=="oracle" else 192
        require(int(x["n"])==n and int(x["blocks"])==(1 if n==8 else 3),"sample size")
        invalid,losses,alarm=(int(x[a]) for a in ("invalid","losses","alarm"))
        require(0<=invalid<=n and 0<=losses<=n-invalid and 0<=alarm<=n,"event range")
        for label in ("gain","tail"):
            require((x[label]=="")==(invalid>0),"unconditional statistic")
            if invalid==0:
                require(math.isfinite(float(x[label])),"finite outcome")
        if h==500:
            final[k]=dict(x,latency=costs[k]["batch_p95_ms"])
    require(len(costs)==len(final)==176 and len(observed)==880,"method inventory")
    return final


def fmt(v,d=2):
    if v=="":
        return "---"
    x=float(v)
    require(math.isfinite(x),"nonfinite value")
    if d and 0<abs(x)<.5*10**-d:
        return ("$<" if x>0 else "$>-")+format(10**-d,"."+str(d)+"f").lstrip("0")+"$"
    return "$"+format(x if x else 0,"."+str(d)+"f")+"$"


def line(label,values):
    return " & ".join([label]+list(values))+r"\\"


def plans(final):
    for title,panel,p,arm in (
        ("C","planning","contrast","raw"),("S","references","state","raw"),
        ("D","gates","direct","raw"),("FIR","references","fir","raw"),
        ("Kalman","history","history","linear_mpc"),("Fixed gain","history","history","linear_fixed_mpc"),
        ("Regularized","history","history","linear_reg_mpc"),
        ("C, short fit","history","history","contrast_mpc"),("S, short fit","history","history","state_mpc"),
        ("Long filter","history","history","kf_history_anchor_mpc"),
        ("Long fit","history","history","kf_history_mpc"),("DMDc","history","history","dmdc_kf_lqr"),
        ("Menu","planning","contrast","menu_zero_4"),("Menu R","planning","contrast","menu_riccati_4"),
        ("Menu V","planning","contrast","menu_value_4"),("Pulse","planning","contrast","pulse_zero_4"),
        ("Joint","planning","contrast","joint_zero_4"),("Pulse R","planning","contrast","pulse_riccati_4"),
        ("Joint R","planning","contrast","joint_riccati_4"),("Field menu","planning","contrast","field_zero_4"),
        ("Field R","planning","contrast","field_riccati_4"),("Field V","planning","contrast","field_value_4"),
        ("Field pulse","fieldpulse","contrast","fieldpulse_zero_4"),
        ("Field joint","planning","contrast","fieldjoint_zero_4")):
        if title in ("Kalman","Menu","Field menu"):
            yield r"\midrule"
        row=[]
        for env in ENV:
            x=final[env,panel,p,arm]
            row.extend([fmt(x["gain"]),fmt(x["tail"]),x["losses"],x["invalid"],x["alarm"],fmt(x["latency"])])
        yield line(title,row)


def horizons(final):
    for key,tag in (("menu_zero","Menu"),("menu_riccati","Menu R"),("menu_value","Menu V"),
                    ("pulse_zero","Pulse"),("joint_zero","Joint")):
        row=[]
        for env in ENV:
            for h in (1,2,4,8,16):
                arm="joint_zero_1" if h==1 and key=="pulse_zero" else key+"_"+str(h)
                row.append(fmt(final[env,"planning","contrast",arm]["gain"]))
        yield line(tag,row)


def gates(final):
    names=(("quarter","1/4"),("half","1/2"),("threequarter","3/4"),("bare","No margin"),
           ("constant","Constant"),("gate","Scaled"),("short","No tail"),("temporal","Temporal"),
           ("temporal_gate","Temporal +"),("penalty","Penalty"),("matched","Matched"),
           ("threshold","Threshold"),("random","Random"),("true_short","True step"),("true_gate","True +"))
    for p in ("contrast","direct"):
        if p=="direct":
            yield r"\midrule"
        for arm,tag in names:
            row=[]
            for env in ENV:
                x=final[env,"gates",p,arm]
                require(x["invalid"]=="0" and x["alarm"]=="0","gate eligibility")
                n=float(x["nonzero"])*192*500
                require(abs(round(n)-n)<1.e-4,"action count")
                row.extend([fmt(x["gain"]),fmt(x["tail"]),x["losses"],str(round(n)),fmt(x["rms"],3),
                            fmt(x["latency"])])
            yield line(("C " if p=="contrast" else "D ")+tag,row)


def build(src,out):
    final=data(src)
    out.mkdir(parents=True,exist_ok=True)
    for f in (plans,horizons,gates):
        body="\n".join(f(final))+"\n\\bottomrule\n"
        (out/("decision-"+f.__name__+".tex")).write_text(body,encoding="ascii",newline="\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("src",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    build(args.src,args.out)
