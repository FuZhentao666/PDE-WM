"""Independent probability, cost and ranking checks. Only NumPy is needed."""
import numpy as np

if __package__:
    from . import risk_tables as rt
else:
    import risk_tables as rt


FIELDS=("n","invalid","invalid_loss","invalid_event","mae","sign_error","base_rate","positives",
        "auroc","auprc","brier","ece")
EXTRA=("mean_probability","bias","centered","variance","mean_excess","mean_prediction")
PREFIX=("constant","sensor_norm","action_norm","ridge","increments","projected","true_gap")
PULSE=("constant","sensor_norm","action_norm","ridge","temporal","true_norm","true_local","true_gap","true_error")
FLASH=("d20","d50","d250")
NA=float("nan")


def agree(actual,expected,tag="inconsistent estimate"):
    np.testing.assert_allclose(actual,expected,atol=2.e-10,rtol=2.e-11,equal_nan=True,err_msg=tag)


def rank(y,p):
    """Group by distinct score. Count negatives strictly below each positive plus half the ties."""
    _,key,n=np.unique(p,return_inverse=True,return_counts=True)
    hit=np.bincount(key,weights=y,minlength=len(n))
    miss=n-hit
    if not hit.sum():
        return NA,NA
    concordant=hit@(np.cumsum(miss)-miss*.5)
    auc=concordant/(hit.sum()*miss.sum()) if miss.sum() else NA
    precision=hit[::-1].cumsum()/n[::-1].cumsum()
    ap=precision@hit[::-1]/hit.sum()
    return auc,ap


def scores(y,f,a,p,member=None):
    """Loss and event validity are separate. Never use a complete-case average."""
    y,f,a,p=[np.asarray(x,dtype=float) for x in (y,f,a,p)]
    rt.require(y.ndim==1 and y.shape==f.shape==a.shape==p.shape,"unpaired prediction")
    out=dict.fromkeys(FIELDS+EXTRA,NA)
    bins=np.full((10,3),np.nan)
    if member is not None:
        member=np.asarray(member)
        rt.require(member.shape==y.shape,"subgroup size")
        if not np.isfinite(member).all():
            return out,bins
        rt.require(np.isin(member,(0,1)).all(),"subgroup definition")
        y,f,a,p=[x[member.astype(bool)] for x in (y,f,a,p)]
    numeric=np.isfinite(y)&np.isfinite(f)
    classified=np.isfinite(a)&np.isfinite(p)
    out.update(n=len(y),invalid=np.count_nonzero(~(numeric&classified)),invalid_loss=np.count_nonzero(~numeric),
               invalid_event=np.count_nonzero(~classified))
    if not len(y):
        out["positives"]=0
        bins[:,0]=0
        return out,bins
    rt.require(((a==0)|(a==1)|~np.isfinite(a)).all(),"event not binary")
    rt.require(((p>=0)&(p<=1)|~np.isfinite(p)).all(),"probability out of bounds")
    if numeric.all():
        out.update(mae=np.abs(y-f).mean(),sign_error=np.not_equal(y>0,f>0).mean(),
                   mean_excess=y.mean(),mean_prediction=f.mean())
    if np.isfinite(a).all():
        out.update(base_rate=a.mean(),positives=int(a.sum()),variance=a.var())
    if classified.all():
        k=np.clip(np.floor(10*p).astype(int),0,9)
        n=np.bincount(k,minlength=10)
        totals=[np.bincount(k,weights=v,minlength=10) for v in (p,a)]
        bins[:,0]=n
        for j,v in enumerate(totals,1):
            np.divide(v,n,out=bins[:,j],where=n>0)
        diff=p-a
        roc,ap=rank(a,p)
        out.update(auroc=roc,auprc=ap,brier=diff@diff/len(p),ece=np.abs(totals[0]-totals[1]).sum()/len(p),
                   mean_probability=p.mean(),bias=diff.mean()**2,centered=np.mean((diff-diff.mean())**2))
        rt.require(abs(out["bias"]+out["centered"]-out["brier"])<1.e-12,"Brier decomposition")
    return out,bins


def columns(x,prefix,index=None):
    return {k[len(prefix):]:a[index] if index is not None else a for k,a in x.items() if k.startswith(prefix)}


def check_linear(a):
    """Use the seven unstandardized features, including the logged intercept separately."""
    c=a["coefficients"]
    rt.require(c.shape==(4,2,8) and a["features"].shape==(2,a["pred"].shape[-1],7),"projected shape")
    for i in range(4):
        x=a["features"][i%2]
        v=x@c[i,:,1:].T+c[i,:,0]
        base=a["constant_prob"][i]
        p=np.exp(-np.logaddexp(0.,-v[:,1])) if base<0 else np.full(len(x),base)
        finite=np.isfinite(x).all(1)
        agree(a["pred"][i,5],np.where(finite,v[:,0],np.nan),"projected loss")
        agree(a["prob"][i,5],np.where(finite,p,np.nan),"projected probabilities")


def verify(a,tasks,methods,ntasks=None):
    """Return independently recomputed scores for each task, method and subgroup."""
    n=len(tasks) if ntasks is None else ntasks
    rt.require(a["loss"].shape==a["event"].shape==a["subset"].shape and a["loss"].shape[0]==len(tasks)
               and a["pred"].shape==a["prob"].shape==(len(tasks),len(methods),a["loss"].shape[1]),"array axes")
    if tuple(methods)==PREFIX and not (a["fit_failed"].any() or a["fit_invalid"].any()):
        check_linear(a)
    rows=[]
    for kind,k in (("all","metrics"),("subset","conditional")):
        bk="calibration" if kind=="all" else "conditional_calibration"
        pairs=np.full_like(a[k][:n],np.nan)
        bins=np.full_like(a[bk][:n],np.nan)
        for i,name in enumerate(tasks[:n]):
            member=None if kind=="all" else a["subset"][i]
            for j,method in enumerate(methods):
                q,b=scores(a["loss"][i],a["pred"][i,j],a["event"][i],a["prob"][i,j],member)
                bins[i,j]=b
                pairs[i,j]=[q[u] for u in FIELDS]
                rows.append(dict(task=name,method=method,population=kind,**q))
        agree(a[k][:n],pairs,"proper scores or ranking")
        agree(a[bk][:n],bins,"calibration counts or means")
    return rows


def refit_projected(a,indices):
    """Refit the primary predictor by augmented least squares and direct IRLS on saved training features."""
    models=[]
    for i in range(4):
        x=a["features"][indices,i%2].reshape(-1,7)
        y=a["loss"][indices,i].ravel()
        e=a["event"][indices,i].ravel()
        rt.require(np.isfinite(x).all() and np.isfinite(y).all() and np.isin(e,(0,1)).all(),"fit inputs")
        mu=x.mean(0)
        sigma=x.std(0)
        inv=np.divide(1.,sigma,out=np.zeros_like(sigma),where=sigma>1.e-12)
        z=np.column_stack((np.ones(len(y)),(x-mu)*inv))
        reg=np.eye(z.shape[1])*.05*len(x)
        reg[0,0]=0
        coef=np.linalg.lstsq(np.vstack((z,np.sqrt(reg))),np.r_[y,np.zeros(8)],rcond=None)[0]
        logit=np.zeros(8)
        if 0<e.mean()<1:
            for _ in range(40):
                p=.5+.5*np.tanh(.5*(z@logit))
                w=p*(1.-p)
                lhs=z.T@(w[:,None]*z)+reg
                rhs=z.T@(w*(z@logit)+e-p)
                logit=np.linalg.solve(lhs,rhs)
                p=.5+.5*np.tanh(.5*(z@logit))
                if np.max(np.abs(z.T@(p-e)+reg@logit))/len(e)<1.e-13:
                    break
            else:
                raise ValueError("logistic fit did not converge")
        models.append((mu,inv,coef,logit,e.mean()))
    return models


def check_refit(models,test):
    max_regr,max_prob=0.,0.
    for i,(mu,inv,coef,logit,rate) in enumerate(models):
        x=test["features"][i%2]
        z=np.column_stack((np.ones(len(x)),(x-mu)*inv))
        cost=z@coef
        prob=.5+.5*np.tanh(.5*(z@logit)) if 0<rate<1 else np.full(len(x),rate)
        rt.require(np.isfinite(test["pred"][i,5]).all() and np.isfinite(test["prob"][i,5]).all(),
                   "incomplete primary forecast")
        max_regr=max(max_regr,np.max(np.abs(cost-test["pred"][i,5])))
        max_prob=max(max_prob,np.max(np.abs(prob-test["prob"][i,5])))
    rt.require(max_regr<1.e-7 and max_prob<1.e-6,"recomputed model predictions disagree")
    return max_regr,max_prob
