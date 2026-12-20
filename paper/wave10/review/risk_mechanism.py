"""Cancellation and same-history comparisons. Uses only released development panels."""
from pathlib import Path
import argparse
import numpy as np

if __package__:
    from . import risk_tables as rt, risk_scorecheck as sc
else:
    import risk_tables as rt, risk_scorecheck as sc

DATES=(20,50,250)
NA=float("nan")


def relative(a,q,fee,d,valid):
    """Smallest relative error in the two independently perturbed components that allows a tie."""
    rt.require(a.shape==q.shape==fee.shape==d.shape==valid.shape and valid.dtype==bool,"valid components")
    rt.require((q[valid]>=0.).all() and (fee[valid]>=0.).all(),"nonnegative square and fee")
    np.testing.assert_allclose((a+q+fee)[valid],d[valid],atol=2.e-8,rtol=2.e-10)
    weight=np.abs(a)+q
    return np.divide(d,weight,out=np.full(d.shape,np.nan),where=valid&(weight>0))


def diagnostics(record,x,k):
    gain=x["gain"][-1]
    d=x["net"][k,-1]
    a=x["alignment"][k,-1]
    q=x["square"][k,-1]
    fee=x["fee"][k,-1]
    accepted=x["accepted"][k]
    change=np.where(np.isfinite(gain),gain<0,False)
    valid=x["valid_branch"][k,-1]
    ratio=relative(a,q,fee,d,valid)
    selected=accepted&valid
    paid=selected&(d>0)
    n=len(d)
    def mean(v):
        return v.mean() if valid.all() and np.isfinite(v).all() else NA
    key=dict(record,period=DATES[k])
    row=dict(key,n=n,invalid=int((~valid).sum()),invalid_control=int((~np.isfinite(gain)).sum()),
             undefined=int((~np.isfinite(ratio)).sum()),negative_alignment=int((valid&(a<0)).sum()),
             accepted=int(accepted.sum()),costly=int((valid&(d>0)).sum()),accepted_costly=int(paid.sum()),
             accepted_costly_control_loss=int((paid&change).sum()),accepted_costly_control_gain=int((paid&(gain>0)).sum()),
             control_loss=int(change.sum()),gain=mean(gain),net=mean(d),abs_net=mean(abs(d)),
             alignment=mean(a),square=mean(q),fee=mean(fee),size=mean(np.abs(a)+q),
             margin=np.median(np.abs(ratio)) if np.isfinite(ratio).all() else NA,
             clear01=int((np.abs(ratio)>.01).sum()),clear05=int((np.abs(ratio)>.05).sum()),
             clear10=int((np.abs(ratio)>.1).sum()))
    # Fixed orientation. Higher always means predicting a greater probability of positive net cost.
    scores=dict(candidate_norm=("proposal",np.linalg.norm(x["proposed"][k],axis=-1)),
                direction_error=("full_field",np.linalg.norm(x["target"][k]-x["direction"][k],axis=-1)),
                local_cost=("one_step",-x["S1"][k,-1]),local_squared_distance=("one_step",x["local_square"][k,-1]),
                local_cost16=("sixteen_steps",-x["S16"][k,-1]),
                max_amplification=("future",x["amplification"][k,-1]),square=("future",q),alignment=("future",a))
    ranks=[]
    for name,(access,v) in scores.items():
        bad=~valid|~np.isfinite(v)
        auc,ap=(NA,NA) if bad.any() else sc.rank((d>0).astype(float),v)
        ranks.append(dict(key,signal=name,access=access,n=n,positive=int(((d>0)&valid).sum()),
                          invalid=int(bad.sum()),auroc=auc,auprc=ap))
    return row,ranks


def cells(root):
    for source in ("factors","phase","modes"):
        m,x=rt.panel(root,source)
        rt.require(tuple(m["dates"])==DATES,"different pulse dates")
        for j,v in enumerate(m["jobs"]):
            c=v["config"]
            rt.require(c["policy"]=="veto" and c["proposal"]=="contrast" and c["n"]==64 and c["horizon"]==500,
                       "wrong experiment")
            yield dict(panel=source,env=c["env"],variant=c["variant"],fit=c["fit"]),sc.columns(x,"",j)


def rows(root):
    records=[]
    ordering=[]
    for key,x in cells(root):
        for k in range(3):
            r,u=diagnostics(key,x,k)
            records.append(r)
            ordering.extend(u)
    return records,ordering


def base(root):
    p,x=rt.panel(root,"factors")
    by={}
    for e in rt.ENV:
        group=[j for j,v in enumerate(p["jobs"]) if v["config"]["env"]==e and v["config"]["variant"]=="base"]
        rt.require([p["jobs"][g]["config"]["fit"] for g in group]==[0,1,2],"baseline fits")
        def get(k):
            return x[k][group,1,-1].ravel()
        a,q,fee,d,ok=map(get,("alignment","square","fee","net","valid_branch"))
        ratio=relative(a,q,fee,d,ok)
        accepted=x["accepted"][group,1].ravel()
        approval=x["S1"][group,1,-1].ravel()>0
        gain=x["gain"][group,-1].ravel()
        rt.require(np.isfinite(gain).all() and ok.all() and np.isfinite(ratio).all() and
                   np.array_equal(accepted,approval),"required plot data missing or acceptance tolerance binds")
        rt.require(np.array_equal(x["forecast_favorable"][group],np.ones((3,64),bool)),"missing strict decisions")
        by[e]=dict(ratio=ratio,gain=gain,d=d,accepted=accepted,fee=fee,alignment=a,square=q)
    return by


def figure(data,out):
    if __package__:
        from . import risk_feedback_figures as style
    else:
        import risk_feedback_figures as style
    plt=style.plt
    fig,axes=plt.subplots(1,2,figsize=(11.4,5.1),sharey=True)
    fig.subplots_adjust(left=.085,right=.976,top=.725,bottom=.24,wspace=.09)
    fig.text(.035,.93,"Can one pulse predict the outcome of feedback?",size=17,weight="bold",color=style.INK)
    fig.text(.035,.86,"Original forcing   /   decision 50 to H500   /   3 fits × 64 development starts in each flow",
             size=10.5,color=style.TEXT)
    fig.legend(handles=[style.key("Accepted, saves",style.GOOD),style.key("Accepted, costs more",style.BAD),
                        style.key("Rejected",style.TEXT,False)],loc="lower center",ncol=3,frameon=False,
               bbox_to_anchor=(.5,-.002),fontsize=9.5,handletextpad=.4)
    for ax,env in zip(axes,rt.ENV):
        w=data[env]
        x,y=100*w["ratio"],w["gain"]
        rt.require(np.max(abs(x))<15.5 and np.max(abs(y))<80,"point outside figure")
        style.spine(ax)
        ax.grid(axis="both",color=style.FINE,lw=.65)
        ax.axvspan(-5,5,color="#EEF4F7",zorder=-1)
        ax.axhline(0,color=style.TEXT,lw=.95,zorder=1)
        ax.axvline(0,color=style.TEXT,lw=.95,zorder=1)
        ax.set_ylim(-80,80)
        ax.set_yticks(np.arange(-75,76,25))
        ax.set_xlim(-15.5,15.5)
        ax.set_xticks(np.arange(-15,16,5))
        a=w["accepted"]
        costly=a&(w["d"]>0)
        ax.scatter(x[~a],y[~a],s=22,facecolors='none',edgecolors=style.TEXT,linewidths=.85,zorder=2)
        for keep,color in ((a&~costly,style.GOOD),(costly,style.BAD)):
            ax.scatter(x[keep],y[keep],s=24,c=color,edgecolors='white',linewidths=.45,alpha=.88,zorder=3)
        loss=int((costly&(y<0)).sum())
        ax.set_title(env.capitalize()+"     "+str(loss)+" / "+str(int(costly.sum()))+
                     " costly accepted pulses on losing paths",color=style.INK,fontsize=10,weight="bold",
                     loc="left",pad=10)
    axes[0].set_ylabel("Feedback gain over no action (%)",size=10.5,color=style.INK,labelpad=8)
    fig.text(.53,.135,r"Single pulse then stop     $100 D / (|A|+Q)$    (%)",ha="center",size=11,color=style.INK)
    style.save(fig,out,"pulse_feedback",("png",))


def run(root,out,plots=None):
    a,b=rows(root)
    rt.write_table(out/"cancellation.csv",a)
    rt.write_table(out/"pulse_ranks.csv",b)
    print("mechanism",len(a),"rankings",len(b))
    if plots is not None:
        figure(base(root),plots)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--plots",type=Path)
    args=cli.parse_args()
    run(args.root,args.out,args.plots)
