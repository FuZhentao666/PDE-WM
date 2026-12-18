"""Exact lag benchmark for the nominal, load-only saving in the parity experiment.

No learned parameters, forcing sequences or held-out records are required.
Use the deployed single-precision operators as fixed real matrices. The input
law is continuous. The independent numerical check integrates the original
action rule, including both constraints, over the underlying random variables.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pde_wm import wave10_parity as parity, wave10_phase as ph
from pde_wm.wave10.forcing import coefficients, feedback
from pde_wm.wave10.common import tensor_id

DEFAULT = ROOT/"results/wave10_archive/phase_law"

OMEGA = math.pi/8
HORIZONS = (20, 50, 100, 200, 500)
GAMMA_AT_JUMP = -(1.05**2 / ph.AMP_SECOND) * math.sin(.4*math.pi)/(.4*math.pi)


def geometry(data, env, jet):
    """Match Linux float32 matrices bitwise to both development trace headers.

    Fresh host reconstruction is also checked with tolerance since FFT and
    Gaussian evaluations can differ slightly between the two CPU libraries.
    """
    path = data.parent/"phase/records"/f"parity_development_{env}.jsonl.gz"
    with gzip.open(path,"rb") as f:
        headers = [json.loads(line)["metrics"]["design"] for line in f]
    refs = [r for r in headers if r["env"] == env and r["jet"] == jet]
    if len(refs)!=2 or refs[0]!=refs[1]:
        raise ValueError("Missing or inconsistent development geometry")
    ref = refs[0]
    with np.load(data/f"{env}_j{jet}.npz",allow_pickle=False) as arrays:
        ops = {k:torch.from_numpy(arrays[k]) for k in arrays.files}
    tags = dict(native="native",full="load",forcing_span="projector",design="nominal_design",
                original="fixed_response")
    if set(ops)!=set(tags)|{"H"} or ops["H"].tolist()!=ref["control_metric"]:
        raise ValueError("Incorrect operator or control metric")
    if any(tensor_id(ops[k])!=ref[v] for k,v in tags.items()):
        raise ValueError("Host geometry does not match the archived design")
    pde, fresh, _, _ = parity.operators(env,jet,2,"cpu",True)
    if pde.kf != 4 or pde.resolution != 64:
        raise ValueError("Wrong phase convention")
    fresh["design"] = ph.harmonic_decoder(pde,ph.metadata(env))[0]
    for k,v in ops.items():
        torch.testing.assert_close(fresh[k],v,rtol=3.e-5,atol=2.e-6)
    return {k:v.double() for k,v in ops.items()}


def renewals(h):
    """Marginal jump probabilities at t=0,...,h-1 after the initial draw."""
    if h < 2:
        raise ValueError("At least one noninitial frame required")
    w = np.zeros(h)
    w[0] = 1.
    for t in range(h):
        start = t+(7 if t == 0 else 9)
        w[start:start+6] += w[t]/6
    w[0] = 0.
    return w


def correlation(h):
    p = float(renewals(h).sum()/(h-1))
    return 1.-p+p*GAMMA_AT_JUMP


def margin(ops):
    n, p = ops["native"], ops["forcing_span"]
    pre, post = [1.3*float(m.abs().sum(0).max()) for m in (n,n@p)]
    if max(pre,post) >= 1.2:
        raise ValueError("Linear rule would not be guaranteed")
    return pre, post

def lag_parameters(ops, jet, h):
    pre, post = margin(ops)
    hess, m = ops["H"], ops["full"]
    w = ops["native"] @ ops["forcing_span"]
    if (not torch.equal(hess.T, hess) or float(torch.linalg.eigvalsh(hess).min()) <= 0):
        raise ValueError("A symmetric positive control metric is required")
    cost = float((w@hess*w).sum())
    if cost <= 0:
        raise ValueError("Empty projected response")
    alpha, beta = [float((w@hess*(ph.measured_components(g)@m)).sum())/cost for g in (jet,jet+4)]
    gamma = correlation(h)
    k = (h-1.)/h*ph.VAR*cost
    cos, sin = 2*gamma*alpha, 2*gamma*beta
    radius = math.hypot(cos,sin)
    if cos <= 1. or radius <= 1.:
        raise ValueError("Expected positive saving at alignment and two zero crossings")
    center, width = math.atan2(sin,cos)/OMEGA, math.acos(1./radius)/OMEGA
    return dict(alpha=alpha, beta=beta, pre_max=pre, post_max=post, gamma=gamma, k=k,
                cos=cos, sin=sin, negative_root=center-width, positive_root=center+width)


def saving(params, d):
    return params["k"]*(params["cos"]*math.cos(OMEGA*d)+params["sin"]*math.sin(OMEGA*d)-1.)


def quadrature():
    """Return prior coefficients, current jump coefficients and product weights.

    Four periodic nodes integrate up to degree two in each uniform phase.
    Two-point Gauss integrates amplitude products exactly. Integrate the two
    signed phase changes independently with eight nodes per positive magnitude.
    """
    x, w = np.polynomial.legendre.leggauss(8)
    a = 1.05+np.array([-1., 1.])*.25/math.sqrt(3.)
    phi = np.arange(4)*math.pi/2.
    jump = np.concatenate([math.pi*(1+.4*x), -math.pi*(1+.4*x)])
    weights = np.tile(w, 2)/4
    y,x,old,new,i,j = np.meshgrid(phi,phi,a,a,np.arange(16),np.arange(16),indexing="ij")
    def stack(*args):
        return torch.from_numpy(np.stack(args,-1).reshape(-1,3))
    before = coefficients(stack(y, x, old))
    after = coefficients(stack(y+jump[i], x+jump[j], new))
    prob = torch.from_numpy((weights[i]*weights[j]/64).ravel())
    if abs(float(prob.sum())-1.) > 1.e-13:
        raise ValueError("Invalid quadrature weights")
    return before, after, prob


def direct(ops, jet, d, grid):
    before, after, prob = grid
    q = before @ ph.measured_components(jet+d).T @ ops["native"]
    action = -feedback(q, "forcing_span", ops)
    def evaluate(coeff):
        values = -(action@ops["H"]*(action+2.*(coeff@ops["full"]))).sum(1)
        return float(values@prob)
    return evaluate(before), evaluate(after)


def verify(out, data=DEFAULT):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True,parents=True)
    grid = quadrature()
    error = 0.
    rows = []
    cases = []
    for env in sorted(ph.TASKS):
        for jet in ph.ACTUATORS:
            ops = geometry(data,env,jet)
            check = {d:direct(ops,jet,d,grid) for d in range(17)}
            for h in HORIZONS:
                params = lag_parameters(ops,jet,h)
                n_jump = float(renewals(h).sum())
                cases.append(dict(environment=env,jet=jet,horizon=h,jumps=n_jump,**params))
                for d,(regular,switched) in check.items():
                    expectation = ((h-1.-n_jump)*regular+n_jump*switched)/h
                    analytic = saving(params,d)
                    error = max(error,abs(analytic-expectation))
                    rows.append(dict(environment=env,jet=jet,horizon=h,displacement=d,
                                     saving=analytic,normalized=analytic/params["k"],
                                     unchanged=regular,jump=switched,quadrature=expectation))
    if error >= 1.e-12 or len(rows) != 340:
        raise ValueError(f"Disagreement with the feedback rule {error}")
    result = dict(input="continuous multi_jump",target="nominal_saving",refine=2,
                  quadrature_nodes=len(grid[0]), max_error=error, gamma_jump=GAMMA_AT_JUMP,cases=cases)
    with (out/"lag.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out/"verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DEFAULT)
    parser.add_argument("--out",type=Path,default=DEFAULT)
    args = parser.parse_args()
    report = verify(args.out,args.data)
    print("Maximum absolute error", report["max_error"])
    for case in report["cases"]:
        if case["horizon"] == 500:
            print(case)
