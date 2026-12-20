"""Link three independent flux integrations to every 32nd registered integer future group."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
if __package__:
    from . import risk_reveal_flux as f, risk_reveal_review as rr
else:
    import risk_reveal_flux as f, risk_reveal_review as rr

rt,need=rr.rt,rr.need
REV="512fcf5454e4bb441da99b60b73dbb0b06cf8806"


def inventory(root):
    m,x=rt.panel(root,"reveal_flux")
    jobs=m["jobs"]
    need(m["revision"]==REV and m["receipt"]==rr.rr.digest(jobs) and
         [q["config"] for q in jobs]==f.roster("pilot")+f.roster("resolve"),"protocol")
    for k in ("pilot","resolve"):
        need(any(s.split()[0]=="0" for s in m["exits"][k].values()),"unclosed stage")
    code={}
    for mod in (f,f.fx,f.fx.flow):
        path=Path(mod.__file__)
        raw=path.read_bytes().replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")
        code[path.name]=hashlib.sha256(raw).hexdigest()
    items={}
    work=[]
    q=f.a.phase.read(Path(root)/"flux_demo"/"jets.npz","jets")
    fee=.01*np.mean(q["action"]**2)
    for i,j in enumerate(jobs):
        c=j["config"]
        info=j["info"]
        index=i if i<3 else i-3
        name=c["stage"]
        group,key=c["group"],c["scheme"]
        g,k,n=f.SPECS[key]
        a=j["attempts"][-1]
        rr.rw.check_attempt(j,REV)
        y={h:u[i] for h,u in x.items()}
        dig={h:rr.audit.fingerprint(u) for h,u in y.items()}
        need(j["job"]==f"{name}_{index:04d}_{rr.rr.digest(c)[:10]}" and info["config"]==c and
             a["parent_exit"]["code"]==0 and a["pid"]==a["parent_exit"]["pid"] and
             dig==info["results"] and info["source_code"]==code,"branch lineage")
        d,id_=f.inputs(group,q["before"][-1])
        np.testing.assert_allclose(y["drivers"],d,rtol=0.,atol=2.e-14)
        need(info["inputs"]==id_ and info["cutoff"]==k and g==info["grid"] and n==info["substeps"] and
             info["steps"]==n*(49+2*int(y["counts"].sum())) and np.isclose(y["fee"],fee,rtol=0,atol=1.e-16),
             "clock or effort")
        val,valid=f.audit(y)
        valid &= bool(np.isfinite(y["history"]).all())
        need((group,key) not in items,"duplicate solver")
        items[group,key]=(val,valid,id_)
        work.append(dict(job=j["job"],group=group,grid=key,invalid=int((~valid[-1]).sum()),
                         attempts=len(j["attempts"]),steps=info["steps"],input=id_,records=a["records"],
                         seconds=sum(q["seconds"] for q in j["attempts"])))
    need(len(items)==192,"incomplete groups")
    return items,work


def records(data,rows=None):
    for i in f.GROUPS:
        for j,arm in enumerate(f.LABELS):
            for t in f.study.TIMES:
                all_values={}
                for g in f.GRIDS:
                    d,ok,id_=data[i,g]
                    if rows is not None:
                        need(rows[i]["inputs"]==id_,"future signature")
                    all_values[g]=float(d[t-50,j]) if ok[t-50,j] else np.nan
                x=all_values["low"]
                same=lambda y:bool((x>0)==(y>0)) if np.isfinite(x) and np.isfinite(y) else None
                diff=charge=over=None
                if rows is not None:
                    rec=rows[i]["runs"][arm]
                    scalar=rec["values"].get(str(t))
                    if scalar is not None and np.isfinite(x):
                        charge=scalar["error"]/rr.Z
                        diff=abs(x-scalar["poly"][0]/rr.Z)
                        over=diff>charge
                yield dict(group=i,arm=arm,t=t,**all_values,time_match=same(all_values["time"]),
                           full_match=same(all_values["full"]),invalid=not np.isfinite(list(all_values.values())).all(),
                           integer_error=diff,integer_budget=charge,integer_miss=over)


def report(records_):
    for key in ("all",*f.LABELS):
        for t in f.study.TIMES:
            block=[x for x in records_ if x["t"]==t and (key=="all" or x["arm"]==key)]
            need(len(block)==(640 if key=="all" else 64),"missing index")
            valid=lambda k:[x[k] for x in block if x[k] is not None]
            gap=valid("integer_error")
            changes={}
            for g in ("time","full"):
                match=valid(g+"_match")
                changes[g+"_diff"]=sum(not x for x in match)
                changes[g+"_invalid"]=len(block)-len(match)
                changes[g+"_max"]=max(abs(x[g]-x["low"]) for x in block) if len(match)==len(block) else None
            yield dict(arm=key,t=t,n=len(block),**changes,invalid=sum(x["invalid"] for x in block),
                       checked=len(gap),max_integer_error=max(gap) if gap else None,
                       outside=sum(valid("integer_miss")))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--grid-only",action="store_true")
    args=p.parse_args()
    data,work=inventory(args.root)
    full=None if args.grid_only else rr.panel(args.root)[1]
    checks=list(records(data,full))
    rows=list(report(checks))
    tag="grid_only" if args.grid_only else "reveal_grid"
    for k,table in (("starts",checks),("work",work),("summary",rows)):
        rt.write_table(args.out/(tag+"_"+k+".csv"),table)
    for x in rows[:5]:
        print(x)
    need(not any(x["integer_miss"] for x in checks),"unresolved integer discrepancy")


if __name__=="__main__":
    main()
