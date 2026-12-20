"""Reconcile the public CSVs with the registered decisions and print bilingual numeric rows."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path

TASKS = ("turb", "jets")
TESTS = (
    ("turb_amplitude", "Turb，减半外力后由亏转盈，升幅超过 5 点", "Turb, half amplitude"),
    ("jets_phase", "Jets，固定相位后由盈转亏，降幅超过 10 点", "Jets, fixed phases"),
    ("turb_state_and_moves", "Turb，真场联合为正且比三个对照各高 5 点以上", "Turb, field and joint plan"),
    ("turb_checked_prediction", "Turb，预报筛选路径反转", "Turb, veto reversal"),
    ("jets_checked_prediction", "Jets，预报筛选路径反转", "Jets, veto reversal"),
    ("turb_raw_prediction", "Turb，预报传感器路径亏损", "Turb, sensor loss"),
    ("jets_raw_prediction", "Jets，预报传感器路径亏损", "Jets, sensor loss"),
    ("turb_pulse", "Turb，预报第 50 期全提案的最终增费", "Turb, pulse cost"))
METHODS = (
    ("zero", "停控", "Zero"), ("C", "C", "C"), ("S", "S", "S"), ("D", "D", "D"),
    ("FIR", "FIR", "FIR"), ("C_menu", "C 菜单，零终端", "Menu"),
    ("C_riccati", "C 菜单，Riccati", "Menu, Riccati"),
    ("C_learned", "C 菜单，学习终端", "Menu, learned"),
    ("C_pulse", "C 单脉冲", "Pulse, C"), ("C_joint", "C 联合", "Joint, C"),
    ("S_joint", "S 联合", "Joint, S"), ("C_checked", "C 真实筛选", "Veto, C"),
    ("field_menu", "真场菜单", "Field, menu"), ("field_pulse", "真场单脉冲", "Field, pulse"),
    ("field_joint", "真场联合", "Field, joint"))
CONDITIONS = (
    ("base", "原始", "Original"), ("weaker", "半幅", "Half amplitude"),
    ("phase_hold", "固定相位", "Fixed phases"), ("amp_hold", "固定幅度", "Fixed amplitude"),
    ("phase_slow", "相位减速", "Slower phases"), ("mix_shift", "新布局，原相位", "Shift, original phases"),
    ("mix_hidden", "新布局，慢相位", "Shift, slower phases"))
TARGETS = (
    ("turb", "checked", "reversal50"), ("jets", "checked", "reversal50"),
    ("turb", "raw", "loss50"), ("jets", "raw", "loss50"), ("turb", "checked", "d50"))


def require(value, why):
    if not value:
        raise ValueError(why)


def index(folder, name, keys):
    items = {}
    with (folder/(name+".csv")).open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in keys.split())
            require(key not in items, "duplicate "+name+str(key))
            items[key] = row
    return items


def val(row, k):
    return float(row[k]) if row[k] not in (None, "") else float("nan")


def fmt(x, digits=2):
    return format(x, "."+str(digits)+"f") if math.isfinite(x) else "--"


def agree(a, b):
    a, b = (float(x) if x is not None else float("nan") for x in (a, b))
    require((math.isnan(a) and math.isnan(b)) or math.isclose(a,b,rel_tol=5e-10,abs_tol=1e-10),
            "mismatch "+repr((a,b)))


def interval(row, field, digits=2):
    if not math.isfinite(val(row, field)):
        require(not any(math.isfinite(val(row, field+k)) for k in ("_lo","_hi")), "interval without estimate")
        return "--"
    low, high = (val(row, field+k) for k in ("_lo","_hi"))
    require(low <= high, "invalid interval")
    return fmt(val(row,field),digits)+" ["+fmt(low,digits)+", "+fmt(high,digits)+"]"


def render(folder, en=False):
    checks = index(folder,"decisions","test")
    methods = index(folder,"methods","env panel method condition h")
    cost = index(folder,"costs","env method")
    forecasts = index(folder,"forecasts","env history task scope population method")
    effects = index(folder,"forecast_pairs","env history task scope head reference")
    grids = index(folder,"grid_outcomes","env grid h")
    signs = index(folder,"grid_signs","env first second outcome")
    evidence = json.loads((folder/"inference.json").read_bytes())
    gold = evidence["primary"]
    require(len(checks)==len(gold)==8 and len(methods)==290 and len(cost)==28, "incomplete tables")
    rows = {k: [] for k in ("decisions","physical","control","forecast","grid")}
    def put(group, *fields):
        s = [str(a) for a in fields]
        if en:
            require(all("&" not in a and "_" not in a for a in s), "unsafe tex")
            def tex(a):
                if a=="--":
                    return r"\textemdash"
                if "e-" in a:
                    m,p = a.split("e-")
                    return "$"+m+r"\cdot10^{-"+str(int(p))+"}$"
                if a[0] in "-0123456789" and "[" in a:
                    return "$"+a.replace(" [",r"\;[").replace(", ",",")+"$"
                return "$"+a+"$" if a[0]=="-" else a
            rows[group].append(" & ".join(map(tex,s))+r" \\")
        else:
            require(all("|" not in a for a in s), "unsafe markdown")
            rows[group].append("| "+" | ".join("无定义" if v=="--" else v for v in s)+" |")
    for i, (key, cn, label) in enumerate(TESTS, start=1):
        a, q = checks[key,], gold[key]
        k = int(a["k"])
        p = min(1.,8*sum(math.comb(32,j) for j in range(k,33))/2**32)
        require(int(a["index"])==i and int(a["n"])==32 and k==q["wins"] and
                int(a["reject"])==q["reject"]==(k>=24) and int(a["invalid"])==q["unusable"], "test identity")
        agree(val(a,"adjusted"),p)
        agree(q["adjusted"],p)
        bounds = "["+fmt(100*val(a,"family_lo"),1)+", "+fmt(100*val(a,"family_hi"),1)+"]"
        put("decisions", i, label if en else cn, k, a["invalid"], bounds,
            format(p,".4g"), ("Yes" if en else "通过") if k>=24 else ("No" if en else "未通过"))
    for env in TASKS:
        task = env.title()
        for tag, cn, label in CONDITIONS:
            a = methods[env,"physical","checked",tag,"500"]
            b = methods[env,"physical","raw",tag,"500"]
            for x in (a,b):
                require(int(x["n"])==8192 and int(x["blocks"])==32, "physical count")
                for k in ("gain","zero","gap","tail","invalid"):
                    # invalid is a mean count per block in the original inference file.
                    calc = val(x,k)/(32 if k=="invalid" else 1)
                    agree(calc, evidence["estimates"]["/".join((env,x["method"],tag,k))]["mean"])
            put("physical", task, label if en else cn, interval(a,"gain"), fmt(val(a,"paid"),1),
                fmt(val(a,"zero"),1), fmt(val(a,"gap"),1), a["losses"], a["invalid"], fmt(val(b,"gain")))
        for name, cn, label in METHODS:
            a = methods[env,"comparison",name,"base","500"]
            require(int(a["n"])==2048 and int(a["blocks"])==32, "small control count")
            require((int(a["invalid"])==0) == (a["gain"]!="") == (a["tail"]!=""), "survivor mean")
            timing = "--" if name=="zero" else fmt(val(cost[env,name],"choose_p95_ms"),3)
            put("control", task, label if en else cn, interval(a,"gain"), fmt(val(a,"tail")),
                a["losses"],a["invalid"],a["alarm"],fmt(100*val(a,"nonzero"),1),fmt(val(a,"effort"),3),timing)
        for level, cn, label in (("low","原网格","Original"), ("wide","空间加密","Space"),
                                 ("fine","时空加密","Space and time")):
            a = grids[env,level,"500"]
            require(int(a["n"])==128 and int(a["blocks"])==32, "grid count")
            changes = []
            for tag in ("base",a["condition"],"gain_change"):
                if level=="low":
                    changes.append("0")
                else:
                    s = signs[env,"low",level,tag]
                    require(int(s["n"])==128, "paired grid count")
                    changes.append(s["sign_flip"] if int(s["invalid"])==0 else "--")
            put("grid", task, label if en else cn, fmt(val(a,"base")), fmt(val(a,"changed")),
                interval(a,"gain_shift"), a["invalid"],*changes)
    for j, (env,kind,target) in enumerate(TARGETS,4):
        for scope, desc in (("core","核心"),("unseen","未见")):
            pulse = j==8
            head = "temporal" if pulse else "projected"
            loss = "mae" if pulse else "brier"
            a = forecasts[env,kind,target,scope,"all",head]
            b = effects[env,kind,target,scope,head,"best_four"]
            require(int(b["blocks"])==32 and int(float(a["n"]))==8192*(5 if scope=="core" else 2), "forecast n")
            d = 2 if pulse else 4
            agree(val(a,loss), val(b,loss+"_model"))
            m = gold[TESTS[j-1][0]]["margins"][scope+("_mae_above_2pct" if pulse else "_brier_above_002")]
            agree(val(b,loss+"_margin"),m["mean"])
            put("forecast",j, scope.title() if en else desc, fmt(val(b,loss+"_reference"),d), fmt(val(a,loss),d),
                interval(b,loss+"_improvement",d),fmt(val(a,"base_rate"),3),fmt(val(a,"auroc"),3),
                fmt(val(a,"conditional_auc"),3),fmt(val(a,"auprc"),3),fmt(val(a,"ece"),3))
    return {k:"\n".join(v)+"\n" for k,v in rows.items()}


def individual(folder, en=False):
    """Show all five tasks under each drive condition, keeping group tests separate."""
    scores = index(folder, "forecasts", "env history task scope population method")
    pairs = index(folder, "forecast_pairs", "env history task scope head reference")
    lines = []
    for j, (env, kind, task) in enumerate(TARGETS, 4):
        pulse = j == 8
        head = "temporal" if pulse else "projected"
        field = "mae" if pulse else "brier"
        for tag, cn, label in CONDITIONS:
            s = scores[env, kind, task, tag, "all", head]
            b = pairs[env, kind, task, tag, head, "best_four"]
            require(int(s["n"]) == 8192 and int(s["invalid"]) == int(b[field+"_invalid"]) == 0
                    and int(b["blocks"]) == 32, "check missing values before printing "+tag)
            agree(val(s, field), val(b, field+"_model"))
            agree(val(s, "base_rate"), int(s["positives"])/8192)
            require(int(s["positives"]) or not (s["auroc"] or s["auprc"]), "ranking with no events")
            require(int(s["positives"]) < 8192 or not s["auroc"], "ranking with no negatives")
            inc = "--"
            if not pulse:
                q = pairs[env, kind, task, tag, head, "increments"]
                agree(val(q, "brier_model"), val(s, "brier"))
                inc = fmt(val(q,"brier_improvement"),4)
            fields = [str(j),label if en else cn,b[field+"_margin_wins"],s["positives"],
                      fmt(val(b,field+"_improvement"),2 if pulse else 4),inc,
                      fmt(val(s,"mae"),1),fmt(val(s,"sign_error"),3),fmt(val(s,"brier"),4),
                      fmt(val(s,"auroc"),3),fmt(val(s,"auprc"),3),fmt(val(s,"ece"),3)]
            if en:
                lines.append(" & ".join(r"\textemdash" if v=="--" else "$"+v+"$" if v.startswith("-") else v
                                        for v in fields)+r" \\")
            else:
                lines.append("| "+" | ".join(("不适用" if k==5 and pulse else "无定义") if v=="--" else v
                                               for k,v in enumerate(fields))+" |")
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    for tex in (False,True):
        tables = render(args.folder,tex)
        tables["conditions"] = individual(args.folder, tex)
        for name, table in tables.items():
            (args.out/("paired-"+name+(".tex" if tex else ".md"))).write_text(table,encoding="utf8",newline="\n")
