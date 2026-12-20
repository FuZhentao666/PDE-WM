"""Optional fixed-point transform accelerator. Only load a user-built, locally trusted library."""
import argparse
import ctypes as ct
import hashlib
from pathlib import Path
import subprocess
import numpy as np
if __package__:
    from . import risk_integer as m
else:
    import risk_integer as m

SOURCE=Path(__file__).with_suffix(".c")
FLAGS=("-std=gnu11","-O3","-Wall","-Wextra","-Werror","-fPIC","-shared")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Transform:
    def __init__(self,path):
        self.path=Path(path).resolve(strict=True)
        fn=ct.CDLL(str(self.path)).fixed_transform
        arg=np.ctypeslib.ndpointer(dtype=np.int64,flags=("C_CONTIGUOUS","ALIGNED"))
        fn.argtypes=[arg,ct.c_size_t,arg,arg,ct.c_int]
        fn.restype=ct.c_int
        self.fn=fn
        self.order=np.ascontiguousarray(m.ORDER,dtype=np.int64)
        self.twiddle=[]
        for direction in (False,True):
            row=np.zeros((2,64),dtype=np.int64)
            for r,i in m.factors(direction):
                k=len(r)
                row[0,k:2*k]=r
                row[1,k:2*k]=i
            self.twiddle.append(row)

    def __call__(self,z,inverse=False):
        m.need(z.dtype==np.int64 and z.shape[-3:]==(2,64,64) and z.size>0,"shape or type")
        inv=int(bool(inverse))
        x=np.array(z,order="C",copy=True)
        m.need(self.order.shape==(64,) and self.twiddle[inv].shape==(2,64),"transform setup")
        code=self.fn(x,x.size//8192,self.twiddle[inv],self.order,inv)
        m.need(code==0,"native transform range "+str(code))
        return x


def parity(op):
    """Require exact equality including negative halfway cases and noncontiguous inputs."""
    gen=np.random.default_rng(69170813)
    for inverse in (False,True):
        for power in (2,27,50 if inverse else 45):
            m0=1<<power
            x=gen.integers(-m0,m0+1,size=(2,3,2,64,64),dtype=np.int64).swapaxes(3,4)
            x[0,0,0,0,:3]=[0,-1,1]
            np.testing.assert_array_equal(op(x,inverse),m.fft(x,inverse))
        z=np.zeros((2,64,64),dtype=np.int64)
        z[1,0,0]=64*m.Q
        np.testing.assert_array_equal(op(z,inverse),m.fft(z,inverse))
        z[:]=0
        # At the boundary an off-axis synthesis can hit the guard at an intermediate stage.
        for amount in (64*m.Q,64*m.Q+1):
            z[1,2,3]=amount
            try:
                ref=m.fft(z,inverse)
            except ValueError:
                try:
                    op(z,inverse)
                except ValueError:
                    continue
                raise ValueError("transform omitted range check") from None
            np.testing.assert_array_equal(op(z,inverse),ref)


def build(path):
    m.need(not path.exists() and not path.is_symlink(),"destination exists")
    path.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(["gcc",*FLAGS,str(SOURCE),"-o",str(path)],check=True)
    op=Transform(path)
    parity(op)
    print("integer transforms match",digest(SOURCE),digest(path),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("library",type=Path)
    build(p.parse_args().library)
