"""Zero-degree Jet trajectories with wider checked grid ranges. Same arithmetic as risk_integer.

The wider bounds apply only before an unscaled degree-zero flux product.
See WAVE10_RISK_REVEAL.md for the new magnitude and residual checks.
"""
import numpy as np
if __package__:
    from . import risk_velocity as v
else:
    import risk_velocity as v
m=v.m


def physical(z,transform):
    m.check_state(z)
    m.need(z.shape[1]==1,"only a constant response")
    norm=m.norm2(z)
    m.need(np.all(norm<=(8*m.COARSE)**2),"state norm")
    jz=np.stack([-z[:,:,1],z[:,:,0]],axis=2)
    wind=m.scaled(jz,m.Y,m.SAFE)+m.scaled(z,m.X,m.SAFE)
    strain=m.scaled(z,-m.X*m.Y,m.SAFE)+m.scaled(jz,m.X*m.X-m.Y*m.Y,2*m.SAFE)
    grid=transform(np.stack((z,wind,strain)))
    w=m.limit(grid[0,:,:,0],38,"grid omega")
    u=m.limit(grid[1],8,"grid velocity")
    s=m.limit(grid[2],24,"grid strain")
    return w,u,s,norm


def slope(z,f,transform):
    fields=physical(z,transform)
    w,u=fields[:2]
    adv=m.flux(w,u,transform)
    lam=m.R2*m.USE
    visc=-(z//100)*lam+((-(z%100)*lam+50)//100)
    m.need(f.shape==z.shape and np.array_equal(m.real_field(m.limit(f,8,"force")),f),"force support")
    return m.real_field(m.limit(adv+visc+f,48,"rate")),fields


def step(z,r,f,gap,transform):
    m.need(len(z)==len(r),"unmatched radii")
    stage=z
    coeff,changes,rates=[],[],[]
    prev=None
    for i in range(4):
        k,grid=slope(stage,f,transform)
        coeff.append(v.norms(grid))
        changes.append(v.compare(prev,grid))
        rates.append(k)
        prev=grid
        if i<3:
            stage=m.stage(z,k,i+1)
    out=m.endpoint(z,rates)
    return out,[v.advance(r[j],[c[j] for c in coeff],[b[j] for b in changes],gap,False)
                for j in range(len(r))]


def tick(z,r,f,gap,poly,err,transform):
    m.need(len(r)==2 and len(poly)==1,"not a scalar pair")
    for _ in range(10):
        z,r=step(z,r,f,gap,transform)
    (a,b),(ea,eb)=v.payment(z,r)
    return z,r,[poly[0]+b[0]-a[0]],err+ea+eb
