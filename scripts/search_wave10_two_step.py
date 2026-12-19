"""Optional discovery of the two-period multipliers. Use the archived rational check for proof."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import scipy.sparse as sparse

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import two_step as cert


def dot(u,v):
    return .5*(np.outer(u,v)+np.outer(v,u))


def sq(u):
    return np.outer(u,u)


def formulate(clarabel,optimal=False):
    """One symmetric Gram block per time. Variables contain ordinary lower triangular entries."""
    stages=[]
    column=0
    for i in range(cert.H):
        include=(True,i>0,i>1,i<cert.H-1)
        size=sum(include)
        z,p,w,r=np.eye(4)[:,include]
        variables=size*(size+1)//2
        def linear(matrix):
            # A quadratic form has two contributions to every off-diagonal entry.
            rows,cols=np.tril_indices(size)
            return [(column+j,x) for j,x in enumerate(matrix[rows,cols]*(1+(rows!=cols).astype(int))) if x]
        expense=[(column+variables,1.)] if include[3] else []
        y=z-p
        x=y-r
        inspect=dot(y,p-w) if optimal else sq(z-w)-sq(y)
        stages.append(dict(start=column,size=size,cost=linear(sq(x))+expense,base=linear(sq(z)),
                           margin=linear(dot(x,r))+scale(-1,expense),floor=expense+linear(-.02*sq(r)),
                           test=linear(inspect),gap=linear(sq(p)),older=linear(sq(w)),
                           pulse=linear(sq(p-w)),after=linear(sq(p+r)),disp=linear(sq(r))))
        column+=variables+int(include[3])
    cones,indices,rhs,triples=[],{},[],[]
    def add(key,cone,cells):
        indices[key]=slice(len(rhs),len(rhs)+len(cells))
        cones.append(cone)
        for cell in cells:
            triples.extend((len(rhs),j,-x) for j,x in cell)
            rhs.append(0.)
    add("normalization",clarabel.ZeroConeT(1),[sum((v["base"] for v in stages),[])])
    rhs[0]=-1.
    objective=np.zeros(column)
    for i,m in enumerate(stages):
        for k,x in m["cost"]:
            objective[k]-=x
        cells=[]
        # Cone vectorization multiplies off-diagonal entries by sqrt(2).
        for h in range(m["size"]):
            for k in range(h+1):
                cells.append([(m["start"]+len(cells),1. if h==k else np.sqrt(2.))])
        add((i,"gram"),clarabel.PSDTriangleConeT(m["size"]),cells)
        if i<cert.H-1:
            for name in ("margin","floor"):
                add((i,name),clarabel.NonnegativeConeT(1),[m[name]])
        if i:
            add((i,"test"),clarabel.NonnegativeConeT(1),[m["test"]])
            prev=stages[i-1]
            limits=[scale(float(cert.B),prev[u])+scale(-1,m[v]) for u,v in
                    (("after","gap"),("gap","older"),("disp","pulse"))]
            if i==1:
                limits=limits[:1]
            add((i,"lip"),clarabel.NonnegativeConeT(len(limits)),limits)
    rr,cc,v=zip(*triples)
    return (sparse.csc_matrix((column,column)),objective,
            sparse.csc_matrix((v,(rr,cc)),shape=(len(rhs),column)),np.array(rhs),cones),indices


def scale(t,entries):
    return [(k,t*v) for k,v in entries]


def solve(folder,optimal):
    import clarabel
    model,indices=formulate(clarabel,optimal)
    options=clarabel.DefaultSettings()
    options.verbose=False
    options.max_iter=120
    options.max_threads=1
    options.tol_feas=options.tol_gap_abs=options.tol_gap_rel=1.e-10
    options.chordal_decomposition_enable=False
    sol=clarabel.DefaultSolver(*model,options).solve()
    print("Floating candidate",sol.status,-sol.obj_val,-sol.obj_val_dual,flush=True)
    v=np.asarray(sol.z)
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/("two_optima.csv" if optimal else "two_step.csv")
    with path.open("x",encoding="ascii",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(cert.FIELDS)
        for i in range(cert.H):
            def values(k):
                return v[indices[i,k]].tolist() if (i,k) in indices else []
            row=[*(values("margin") or [0]),*(values("test") or [0]),*(values("lip")+[0]*3)[:3]]
            writer.writerow([i+1,*(round(x*cert.SCALE) for x in row)])
    count,pivot=cert.upper(cert.read(path),optimal)
    print("Certified",path,count,"positive pivots, minimum",float(pivot))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True,help="New output folder, separate from the certificate files")
    args=parser.parse_args()
    for test in (False,True):
        solve(args.out,test)
