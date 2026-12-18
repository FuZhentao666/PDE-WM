"""Finite-horizon forced Stokes control calculation with actual jet shapes.

Setting advection to zero preserves the real substep damping and forcing.
The input rule receives exogenous-only increments. It does not close the
feedback loop around a PDE. The quantity predicted is absolute cost saving.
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
from scipy.sparse import csr_matrix
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_phase as ph
from pde_wm.wave10.common import environment,tensor_id
from pde_wm.wave10.load_filter import TAPS
from pde_wm.wave10.study import write_csv
from scripts import verify_wave10_frozen_phase as frozen, verify_wave10_phase_law as lag


def all_correlations(h):
    """Normalized component correlation over every pair of times, no stationarity assumption."""
    w = lag.renewals(h)
    w[0] = 1.
    chi = -np.sinc(.4)
    # Starting immediately after a jump, transform the count of later renewals.
    moment = np.ones(h)
    for n in range(9,h):
        for d in range(9,min(14,n)+1):
            moment[n] += (chi*moment[n-d]-1.)/6
    # next_jump[i,d] gives the mass of next renewal i+d after time i.
    next_jump = np.zeros((h,15))
    for t in range(h):
        for length in range(7,13) if t==0 else range(9,15):
            for age in range(min(length,h-t)):
                next_jump[t+age,length-age] += w[t]/6
    np.testing.assert_allclose(next_jump.sum(1),1.,rtol=1.e-12,atol=1.e-12)
    result = np.ones((h,h))
    for i in range(h):
        for d in range(1,min(h-i,15)):
            result[i,i+d:] += next_jump[i,d]*(lag.GAMMA_AT_JUMP*moment[:h-i-d]-1.)
        result[i:,i] = result[i,i:]
    return result


def input_map(ops, model, sigma, rule):
    """Factor the signal and noise map through two fixed control directions."""
    proj = ops["forcing_span"].numpy()
    if rule=="lag":
        return ops["native"].numpy()@proj, {1:(np.eye(2)[None],np.zeros((2,0,2)))}
    if rule!="frozen":
        raise ValueError("Unknown input model")
    out = {}
    axes = model.directions.numpy()
    np.testing.assert_allclose(axes@axes.T,np.eye(2),atol=1.e-6)
    right_inverse = np.linalg.pinv(axes)
    for m in range(1,TAPS+1):
        w = frozen.kernel(model,m).numpy()
        k = w@right_inverse
        np.testing.assert_allclose(k@axes,w,atol=1.e-13,rtol=1.e-10)
        # Chronological increments from t-m to t-1. Each error is used twice
        # with opposite signs except for the first and last frame.
        noise = -sigma*np.diff(np.pad(k,((1,1),(0,0),(0,0))),axis=0)
        out[m] = ops["design"].numpy().T@k, noise
    return axes@proj,out


def covariances(corr, coefficients):
    """Return E[y_i q_j^T] and E[q_i q_j^T] as [i, j, a, b].

    y are the two input components with variance v. q are the two command
    coordinates in the fixed non-orthogonal basis.
    """
    h = len(corr)
    s = coefficients[1][1].shape[1]
    d = np.zeros((2*h,2*h))
    nz = []
    for t in range(1,h):
        m = min(t,max(coefficients))
        f, noise = coefficients[m]
        d[2*t:2*t+2,2*(t-m):2*t] = f.reshape(m*2,2).T
        if s:
            values = noise.reshape((m+1)*s,2).T
            nz.extend((2*t+i,(t-m)*s+j,v) for i,a in enumerate(values) for j,v in enumerate(a) if v)
    d = csr_matrix(d)
    yy = ph.VAR*np.kron(corr,np.eye(2))
    yq = (d@yy).T
    qq = d@yq
    if s:
        i,j,v = zip(*nz)
        z = csr_matrix((v,(i,j)),shape=(2*h,h*s))
        qq += (z@z.T).toarray()
    return tuple(a.reshape(h,2,h,2).transpose(0,2,1,3) for a in (yq,qq))


def control_period(pde, eigenvalues):
    """One-period homogeneous and source responses under Crank–Nicolson."""
    decay = np.asarray(eigenvalues)/pde.reynolds
    half = decay*pde.dt/2.
    a = (1.-half)/(1.+half)
    b = pde.dt/(1.+half)
    return a**pde.substeps, b*sum(a**i for i in range(pde.substeps))


def accumulate(moment, a, b):
    """Time-indexed propagated bilinear products, one per distinct spatial decay."""
    n = len(moment)
    # Reindex each pair by its later time and absolute lag, counting each
    # diagonal once. Include both orientations for a nonsymmetric cross moment.
    diag = np.empty((n,n,*moment.shape[2:]))
    diag.fill(0.)
    idx = np.arange(n)
    diag[0] = moment[idx,idx]
    for lag_n in range(1,n):
        i = idx[:-lag_n]
        diag[lag_n,lag_n:] = moment[i,i+lag_n]+moment[i+lag_n,i]
    powers = np.asarray(a)[:,None]**idx
    acc = ((np.asarray(b)[:,None]**2*powers)@diag.reshape(n,-1)).reshape(len(a),n,-1)
    decay = np.asarray(a)[:,None]**2
    for t in range(1,n):
        acc[:,t] += decay*acc[:,t-1]
    return acc.reshape(len(a),n,*moment.shape[2:])


def geometry(data, env, jet):
    with np.load(data/"jets.npz",allow_pickle=False) as f:
        shape = np.roll(f["curls"],(jet,jet),axis=(-2,-1))
    with gzip.open(data.parent/"phase/records"/f"parity_development_{env}.jsonl.gz","rb") as f:
        refs = [json.loads(line)["metrics"]["design"] for line in f]
    if {ref["actuator"] for ref in refs if ref["jet"]==jet}!={tensor_id(torch.from_numpy(shape))}:
        raise ValueError("Actuator fingerprint differs from simulation")
    y,x = np.meshgrid(*(2.*np.pi*np.arange(64)/64.,)*2,indexing="ij")
    force = 4.*np.stack((-np.cos(4.*y),np.sin(4.*y),-.5*np.cos(4.*x),.5*np.sin(4.*x)))
    return shape.astype(float),force


def shells(jets):
    """Per-|k|^2 actuation Gram matrices with full complex FFT normalization."""
    k = np.fft.fftfreq(64,d=1./64.)
    eigenvalues,indices = np.unique((k[:,None]**2+k[None,:]**2).ravel(),return_inverse=True)
    transform = np.fft.fft2(jets,norm="forward").reshape(len(jets),-1)
    grams = np.zeros((len(eigenvalues),len(jets),len(jets)))
    for i,u in enumerate(transform):
        for j,v in enumerate(transform):
            grams[:,i,j] = np.bincount(indices.ravel(),weights=(u*v.conj()).real)
    np.testing.assert_allclose(grams.sum(0),jets.reshape(len(jets),-1)@jets.reshape(len(jets),-1).T/4096,
                               atol=1.e-11)
    return eigenvalues,grams


def components(cross_cov, cmd_cov, basis, jet, curls, force, pde, memory):
    jets = (basis@curls.reshape(8,-1)).reshape(2,64,64)
    k,gram = shells(jets)
    if memory:
        a,b = control_period(pde,k)
    else:
        a,b = np.zeros_like(k),np.full_like(k,pde.dt*pde.substeps)
    field = .5*np.einsum("ktij,kij->t",accumulate(cmd_cov,a,b),gram)
    effort = .01/8.*np.einsum("ttij,ij->t",cmd_cov,basis@basis.T)
    # Force lies entirely in the k^2 = 16 eigenspace. Only this shell of the
    # translated jets can contribute to the open-loop expected cross term.
    loc = k==16
    yq = accumulate(cross_cov,a[loc],b[loc])[0]
    f = force.reshape(4,-1)@jets.reshape(2,-1).T/4096
    cross = [np.einsum("tij,ij->t",yq,ph.measured_components(g).numpy()@f) for g in (jet,jet+4)]
    return np.stack((field,effort,*cross),axis=1)


def averages(values, h):
    field,effort,cos,sin = map(float,values[:h].mean(0))
    k = field+effort
    amp = math.hypot(cos,sin)
    center = math.atan2(sin,cos)/lag.OMEGA
    radius = math.acos(k/amp)/lag.OMEGA if amp>k else None
    return dict(field_cost=field,effort=effort,k=k,cos=cos,sin=sin,opt_scale=cos/(2.*k),
                peak=amp-k,negative_root=center-radius if radius is not None else None,
                positive_root=center+radius if radius is not None else None,
                **{f"d{d}":cos*math.cos(lag.OMEGA*d)+sin*math.sin(lag.OMEGA*d)-k for d in (0,2,3,4,8)})

def verify(data,out):
    torch.set_num_threads(1)
    corr = all_correlations(500)
    short = frozen.correlations(500).numpy()
    peak = 0.
    for t in range(1,500):
        m = min(t,6)
        peak = max(peak,float(np.abs(corr[t-m:t+1,t-m:t+1][::-1,::-1]-short[t-1,:m+1,:m+1]).max()))
    if peak>=1.e-11:
        raise ValueError("Short and full correlation disagree")
    reference = {}
    for name,file in (("lag","lag.csv"),("frozen","frozen.csv")):
        with (data/file).open(encoding="utf-8",newline="") as f:
            for row in csv.DictReader(f):
                reference[row["environment"],int(row["jet"]),name,int(row["horizon"]),int(row["displacement"])] = float(row["saving"])
    rows = []
    max_diff = 0.
    for env in sorted(ph.TASKS):
        pde = environment(ph.metadata(env),2)
        model = frozen.load_weights(data,env)
        for jet in ph.ACTUATORS:
            ops = lag.geometry(data,env,jet)
            curls,force = geometry(data,env,jet)
            for rule in ("lag","frozen"):
                basis,coeffs = input_map(ops,model,ph.metadata(env)["noise_std"],rule)
                cross,command = covariances(corr,coeffs)
                for memory in (False,True):
                    values = components(cross,command,basis,jet,curls,force,pde,memory)
                    for h in lag.HORIZONS:
                        stats = averages(values,h)
                        row = dict(environment=env,jet=jet,rule=rule,horizon=h,
                                   physics="stokes" if memory else "instantaneous",**stats)
                        if not memory:
                            for d in (0,2,3,4,8):
                                max_diff = max(max_diff,abs(row[f"d{d}"]-reference[env,jet,rule,h,d]))
                        rows.append(row)
    if max_diff>=2.e-7:
        raise ValueError(f"One-step reduction inconsistent {max_diff}")
    report = dict(max_short_error=peak,max_instantaneous_error=max_diff,rows=len(rows),
                  minimum_eigenvalue=float(np.linalg.eigvalsh(corr).min()))
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"stokes.csv",rows)
    (out/"stokes.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(report)
    for r in rows:
        if r["jet"]==0 and r["horizon"]==500 and r["physics"]=="stokes":
            print(r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=lag.DEFAULT)
    ap.add_argument("--out",type=Path,default=lag.DEFAULT)
    args = ap.parse_args()
    verify(args.data,args.out)
