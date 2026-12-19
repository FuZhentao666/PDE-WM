"""Shared formatting and exact lookups for the Wave 10 analysis."""
import math
import re

from scripts.build_wave10_evidence import require

NAMES={"ks":"KS","jets":"Jets","turb":"Turb","cg_burgers":"Burgers","cg_ac":"Allen–Cahn",
       "cg_ks":"ControlGym KS","ph":"pH","linear":"Linear","free":"Free","gru":"GRU",
       "half.contrast":"C","half.direct":"D","half.state":"S","half.adaptive_linear":"半幅 Linear",
       "zero":"零控制","contrast":"C","direct":"D","state":"S","fir":"FIR","load_filter":"负载滤波"}
NA="—"


def fmt(x,n=2,mult=1.):
    if x is None or x=="":
        return NA
    v=float(x)*mult
    require(math.isfinite(v),"Nonfinite number in a published table")
    if v==0:
        return "0"
    if abs(v)>=1.e5 or abs(v)<.5*10**(-n):
        return f"{v:.2g}"
    return f"{v:.{n}f}"


def ci(r,k,n=2,mult=1.,suffix=("_lo","_hi")):
    x,a,b=(r[k+t] for t in ("",*suffix))
    if a in (None,"") or b in (None,""):
        require(a in (None,"") and b in (None,""),"One-sided missing interval")
        return fmt(x,n,mult)
    require(x not in (None,"") and float(a)<=float(b),"Invalid interval")
    return f"{fmt(x,n,mult)} [{fmt(a,n,mult)}, {fmt(b,n,mult)}]"


def table(head,data):
    def line(r):
        require(len(r)==len(head) and not any("|" in str(v) or "\n" in str(v) for v in r),"Bad table")
        return "| "+" | ".join(str(v) for v in r)+" |"
    require(bool(data),"Empty evidence table")
    def align(i):
        if not i:
            return "---"
        prose=sum(bool(re.search(r"[\u4e00-\u9fff]{3,}",str(r[i]))) for r in data)
        return "---" if prose>=len(data)*.5 else "---:"
    return "\n".join([line(head),line([align(i) for i in range(len(head))]),*(line(r) for r in data)])


def point(z,n=2,mult=1.):
    return ci(dict(p=z["mean"],p_lo=z["ci_low"],p_hi=z["ci_high"]),"p",n,mult)


def lookup(data,fields):
    result={}
    for r in data:
        key=tuple(r[k] for k in fields.split())
        require(key not in result,"Duplicate observation")
        result[key]=r
    return result
