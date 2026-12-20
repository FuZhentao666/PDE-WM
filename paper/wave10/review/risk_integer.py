"""Integer Galerkin reference for one conditional angle. Exact scaled arithmetic, no float FFT.

State shape is (history, coefficient, real/imag, ky, kx). Q=2**54. Every operation
on signed int64 is range checked before overflow can occur. See WAVE10_RISK_ANGLE.md.
"""
from functools import lru_cache
import math
import numpy as np

if __package__:
    from .risk_rkguard import dyadic, Q as ROOT_SCALE
else:
    from risk_rkguard import dyadic, Q as ROOT_SCALE

N, K = 64, 21
Q, HALF = 1 << 54, 1 << 53
BITS = 27
LOW = (1 << BITS)-1
COARSE = 1 << 16
NEG = -np.arange(N)
Y = np.r_[np.arange(N//2),np.arange(-N//2,0)].astype(np.int64)[:,None]
X = Y.T
R2 = X*X+Y*Y
SAFE = np.maximum(R2,1)
USE = (np.maximum(abs(X),abs(Y))<=K)&(R2>0)
PX, PY = X*USE, Y*USE
KEEP = USE&((X>0)|((X==0)&(Y>0)))
ORDER = np.array([int(format(i,"06b")[::-1],2) for i in range(64)])


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def limit(a, n, name):
    need(a.dtype==np.int64 and a.min()>=-n*Q and a.max()<=n*Q, name+" out of range")
    return a


def ceilroot(a):
    return math.isqrt(int(a)-1)+1 if a else 0


def ceildiv(a, b):
    return -((-a)//b)


def scaled(x, num, den):
    """Nearest x*num/den, ties upward. |num|<=den<=2048, |x|<=8Q internally."""
    high = x//den
    return high*num+((x-high*den)*num+den//2)//den


def mul(x, y):
    """Exact round-to-nearest of x*y/Q. Valid within the checked kernel ranges."""
    a,b = x>>BITS,x&LOW
    c,d = y>>BITS,y&LOW
    return a*c+((a*d+b*c+((b*d)>>BITS)+(1<<(BITS-1)))>>BITS)


@lru_cache(None)
def factors(inverse):
    def cos(j):
        lo,hi = dyadic(j,N)
        z = (lo*Q+ROOT_SCALE//2)//ROOT_SCALE
        need(max(abs(lo*Q-z*ROOT_SCALE),abs(hi*Q-z*ROOT_SCALE))*2<=ROOT_SCALE and abs(z)<=Q,"root")
        return z
    arr = []
    for m in (1,2,4,8,16,32):
        u = np.arange(m)*N//(2*m)
        r = np.array([cos(int(t)) for t in u],np.int64)
        i = np.array([cos(N//4-int(t)) for t in u],np.int64)
        arr.append((r,-i if inverse else i))
    return arr


def fft(data, inverse=False):
    """Positive synthesis or negative normalized analysis, in 54-bit fixed point."""
    limit(data,64,"transform input")
    need(data.shape[-3:]==(2,N,N), "transform dimensions")
    x,y = data[...,0,:,:], data[...,1,:,:]
    for _ in range(2):
        x,y = (np.take(a.swapaxes(-1,-2),ORDER,axis=-1) for a in (x,y))
        for r,i in factors(inverse):
            m=len(r)
            a,b=x.reshape(-1,2,m).transpose(1,0,2)
            c,d=y.reshape(-1,2,m).transpose(1,0,2)
            z,w=mul(b,r)-mul(d,i),mul(b,i)+mul(d,r)
            if inverse:
                b[:] = (a-z+1)>>1
                d[:] = (c-w+1)>>1
                a[:] = (a+z+1)>>1
                c[:] = (c+w+1)>>1
            else:
                b[:] = a-z
                d[:] = c-w
                a += z
                c += w
            limit(x,64,"real butterfly")
            limit(y,64,"imaginary butterfly")
    return np.stack([x,y],axis=-3)


def mirror(z):
    return z[...,NEG,:][...,NEG]


def real_field(z):
    """Select one member of each conjugate pair and fill the other exactly."""
    a = z*KEEP
    other = mirror(a)
    other[...,1,:,:]*=-1
    return a+other


def check_state(z):
    limit(z,4,"reference vorticity")
    need(z.ndim==5 and z.shape[1] in (1,3) and z.shape[2:]==(2,N,N) and
         np.array_equal(z,real_field(z)), "not a real projected field")


def coarse(z):
    # Ceiling for magnitudes. Also valid after taking physical grid differences.
    return (np.abs(z)+(Q//COARSE-1))>>(54-16)


def norm2(z, deriv=False):
    # Input limited to 4Q. 8192*4**2*2**32*2048 < 2**61.
    squares = coarse(z)**2
    return ((squares*R2) if deriv else squares).sum(axis=(-3,-2,-1))


def physical(z, transform=fft):
    check_state(z)
    norm = norm2(z)
    need(np.all(norm<=(8*COARSE)**2),"state norm")
    # wind = Ux + i Uy and strain = A11 + i A12, A=sym grad U.
    rw,iw = z[:,:,0],z[:,:,1]
    jz = np.stack([-iw,rw],axis=2)
    wind = scaled(jz,Y,SAFE)+scaled(z,X,SAFE)
    strain = scaled(z,-X*Y,SAFE)+scaled(jz,X*X-Y*Y,2*SAFE)
    grid=transform(np.stack((z,wind,strain)))
    w=limit(grid[0,:,:,0],10,"grid omega")
    u=limit(grid[1],4,"grid velocity")
    s=limit(grid[2],6,"grid strain")
    return w,u,s,norm


def flux(w,u,transform=fft):
    # Taylor polynomial truncation through degree 0 or 2.
    prod = mul(w[:,:,None],u)
    if w.shape[1]==3:
        prod[:,1]=mul(w[:,0,None],u[:,1])+mul(w[:,1,None],u[:,0])
        prod[:,2]=mul(w[:,0,None],u[:,2])+mul(w[:,1,None],u[:,1])+mul(w[:,2,None],u[:,0])
    info = transform(limit(prod,64,"packed flux"),True)
    limit(info,8,"Fourier flux")
    a,b = info[:,:,0],info[:,:,1]
    am,bm=mirror(a),mirror(b)
    # Separate the two real channels before differentiating. Each term <= 21*8 Q.
    fxr,fxi=(a+am+1)>>1,(b-bm+1)>>1
    fyr,fyi=(b+bm+1)>>1,(am-a+1)>>1
    adv=np.stack((fxi*PX+fyi*PY,-fxr*PX-fyr*PY),axis=2)
    return real_field(limit(adv,32,"advection"))


def slope(z,f,transform=fft):
    w,u,s,n = physical(z,transform)
    adv = flux(w,u,transform)
    # Use quotient and remainder for the viscous factor 0 <= s/100 <= 8.82.
    visc = -(z//100)*(R2*USE)+((-(z%100)*(R2*USE)+50)//100)
    need(f.shape==z.shape and np.array_equal(real_field(limit(f,8,"force")),f),"force support")
    rate = real_field(limit(adv+visc+f,48,"rate"))
    return rate,(w,u,s,n)


def stage(z,k,j):
    need(j in (1,2,3), "bad stage")
    den = 200 if j==3 else 400
    return real_field(z+(k+den//2)//den)


def endpoint(z,slopes):
    a,b,c,d=slopes
    s=a+2*b+2*c+d
    x=z+(s+600)//1200
    # Round on the independent half. Ties can break exact conjugacy.
    return real_field(x)


def integer_energy(z):
    """Per-history polynomial. Numerator in units of 1/(2 Q^2)."""
    check_state(z)
    all_rows=[]
    for block in z:
        cols=[list(map(int,t[:,USE].ravel())) for t in block]
        row=[0]*(2*len(cols)-1)
        for i,x in enumerate(cols):
            for j in range(i,len(cols)):
                y=cols[j]
                row[i+j]+=(1 if i==j else 2)*sum(a*b for a,b in zip(x,y))
        all_rows.append(row)
    return all_rows
