"""Independent continuous future cells conditional on one stored Jets history.

See WAVE10_RISK_REVEAL.md. New integer audit. No parameters from a future trajectory
enter the controller, and there is no model training or unsealing code here.
"""
from fractions import Fraction as F
from functools import lru_cache
import hashlib
import json
import time
import numpy as np
if __package__:
    from . import risk_angle as a, risk_scalar as wide
else:
    import risk_angle as a, risk_scalar as wide

m,v,need=a.m,a.v,a.need
M=1<<60
Z=v.Z
GAP=64*Z//M
GROUPS=2048
SEED=5592190509694652416
TIMES=(60,70,80,90,100)
LABELS=("fresh","t60","t70","t80","t90","S","SA","SP","SAX","SAY")
COMPONENTS={"S":(),"SA":(3,),"SP":(1,2),"SAX":(2,3),"SAY":(1,3)}
SAMPLE="continuous_future"
STATUS=("complete","state norm","radius","transform","range")
LIMITS=(10,25,50,100,200,400,800,1600)  # milli-units
VERSION="8a0e13a7d1a595969a1e7b209780a742d7fcf8c2"


def encode(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def fingerprint(x):
    return hashlib.sha256(encode(x)).hexdigest()


def seed(i,j):
    need(type(i) is int and 0<=i<GROUPS and type(j) is int and 0<=j<len(LABELS),"invalid RNG id")
    return SEED+16*i+j


class Stream:
    def __init__(self,k):
        self.gen=np.random.PCG64(k)

    def grain(self):
        return int(self.gen.random_raw())>>4

    def uniform(self,n):
        need(1<=n<=6,"renewal range")
        limit=(1<<64)//n*n
        while True:
            k=int(self.gen.random_raw())
            if k<limit:
                return k%n


def renew(cut,known,stream):
    """One-based period. The last observed duration includes the cut."""
    need(cut in (50,60,70,80,90) and all(k[0]<=cut for k in known),"future leakage")
    rows=list(known)
    last=rows[-1][0] if rows else 50
    low=max(9,cut-last+1)
    while True:
        last+=low+stream.uniform(15-low)
        if last>100:
            return rows
        rows.append((last,stream.grain(),stream.grain(),stream.grain()))
        low=9


def schedules(i):
    base=renew(50,[],Stream(seed(i,0)))
    book={"fresh":base}
    for j,key in enumerate(LABELS[1:],1):
        rng=Stream(seed(i,j))
        if key[0]=="t":
            cut=int(key[1:])
            book[key]=renew(cut,[r for r in base if r[0]<=cut],rng)
        else:
            book[key]=[tuple([r[0]]+[r[k] if k in COMPONENTS[key] else rng.grain() for k in (1,2,3)])
                       for r in base]
    return book


def validate(book):
    need(set(book)==set(LABELS),"missing continuation")
    first=book["fresh"]
    for k,rows in book.items():
        last=50
        for r in rows:
            need(9<=r[0]-last<=14 and len(r)==4 and r[0]<=100 and
                 all(type(y) is int and 0<=y<M for y in r[1:]),"impossible event")
            last=r[0]
        need(0<=100-last<=13 and 3<=len(rows)<=5,"wrong last event")
        if k in COMPONENTS:
            cols=(0,)+COMPONENTS[k]
            same=lambda x:[[r[j] for j in cols] for r in x]
            need(same(rows)==same(first),"leaked factor")
        if k.startswith("t"):
            visible=lambda x:[r for r in x if r[0]<=int(k[1:])]
            need(visible(rows)==visible(first),"changed observed history")


def common(base,rows):
    """Last paid period with identical forcing, for exact deterministic reuse."""
    change=set(map(tuple,base))^set(map(tuple,rows))
    return min([k[0]-1 for k in change]+[100])


def initial(q,old,transform=m.fft):
    seq=q["before"]
    need(seq.shape==(50,3) and np.all(seq[48,:2]!=seq[49,:2]),"first switch")
    w=a.field(q["initial"])[:,None]
    maps=a.field(q["jets"])
    poly,r,err=[0],[31*v.UNIT],0
    fee=sum(a.number(u)**2 for u in q["action"])/800
    checkpoints=[]
    for t in range(58):
        drive=a.forcing(seq[min(t,49)])[None]
        if t<49:
            drive[0,0]+=a.command(q["control"][t],maps)
        else:
            drive=drive.repeat(2,axis=0)
            if t==49:
                w=w.repeat(2,axis=0)
                r=r*2
                drive[1,0]+=a.command(q["action"],maps)
                poly,err=[a.near(fee,Z)],1
        w,r,poly,err=a.tick(w,r,drive,0,poly,err,transform)
        record=a.emit(t+1,w,r,poly,err)
        need(record==old["trace"][t+1],"changed pre-event trajectory")
        checkpoints.append(record)
    return w,checkpoints[-1]


def centers(current,rows):
    out=[]
    y,x,b=map(a.number,current)
    dec=lambda k:F(2*k+1,2*M)
    def turn(phi,grain):
        new=(phi+(F(3,5)+F(4,5)*dec(grain))*a.pi())%(2*a.pi())
        return F(a.near(new,1<<120),1<<120)
    for t,j,k,l in rows:
        y,x=turn(y,j),turn(x,k)
        b=F(4,5)+dec(l)/2
        out.append((t,y,x,b))
    return out


@lru_cache(128)
def force(y,x,b):
    y0,y1=a.circle(y)
    x0,x1=a.circle(x)
    f=np.zeros((2,1,2,64,64),dtype=np.int64)
    f[:,0,:,4,0]=[a.near(-2*b*y0),a.near(-2*b*y1)]
    f[:,0,:,0,4]=[a.near(-b*x0),a.near(-b*x1)]
    return m.real_field(f)


def simulate(w,head,current,rows,shared,base,transform):
    t0=shared
    state,info=(w,head) if t0==58 else base[t0]
    if info is None:
        return {},dict(status="upstream",last=base["last"],shared=t0,steps=0,values={})
    p,r,e=info["poly"].copy(),info["radii"].copy(),info["error"]
    drives={t:force(y,x,b) for t,y,x,b in centers(current,rows)}
    f=a.forcing(current)[None].repeat(2,axis=0)
    for t in sorted(drives):
        if t<=t0:
            f=drives[t]
    storage={}
    values={str(k):base[k][1] for k in TIMES if k<=t0}
    failure="complete"
    last=t0
    hits=0
    for t in range(t0+1,101):
        if t in drives:
            f=drives[t]
        try:
            state,r,p,e=wide.tick(state,r,f,GAP,p,e,transform)
        except ValueError as exc:
            if str(exc)=="state norm":
                failure="state norm"
            elif "out of range" in str(exc):
                failure="range"
            elif str(exc) in ("native transform range 2","native transform range 3"):
                failure="transform"
            else:
                raise
            break
        hits+=1
        if max(r)>=Z:
            failure="radius"
            break
        last=t
        z=a.emit(t,state,r,p,e)
        if base is None:
            storage[t]=(state,z)
        if t in TIMES:
            values[str(t)]=z
    storage["last"]=last
    for h in range(last+1,101):
        storage[h]=(None,None)
    return storage,dict(status=failure,last=last,shared=t0,steps=hits*20,values=values)


def run_one(i,q,w,head,transform=m.fft,progress=False):
    need(a.emit(58,w,[],[],0)["state"]==head["state"] and head["t"]==58,"source")
    book=schedules(i)
    validate(book)
    current=q["before"][-1]
    logs={}
    tic=time.monotonic()
    base=None
    for j,k in enumerate(LABELS):
        stop=58 if not j else common(book["fresh"],book[k])
        cache,info=simulate(w,head,current,book[k],stop,base,transform)
        if not j:
            base=cache
        logs[k]=info
        if progress and j in (0,4,9):
            print("group",i,"through",k,"seconds",round(time.monotonic()-tic,2),flush=True)
    return dict(group=i,seed=seed(i,0),inputs=fingerprint(book),prefix=head["state"],runs=logs)


def check(row,head):
    i=row["group"]
    book=schedules(i)
    validate(book)
    need(row["inputs"]==fingerprint(book) and row["seed"]==seed(i,0) and
         row["prefix"]==head["state"] and set(row["runs"])==set(LABELS),"wrong seed, drivers or prefix")
    base=row["runs"]["fresh"]
    for k in LABELS:
        b=row["runs"][k]
        stop=58 if k=="fresh" else common(book["fresh"],book[k])
        need(b["shared"]==stop and b["status"] in (*STATUS,"upstream") and
             (b["last"]==100)==(b["status"]=="complete"),"bad completion or cache")
        if b["status"]=="upstream":
            need(base["last"]<stop and b["last"]==base["last"] and not b["values"] and
                 b["steps"]==0,"invalid upstream")
            continue
        need(stop<=b["last"]<=100 and b["steps"]==20*(b["last"]-stop+int(b["status"]=="radius"))
             and set(b["values"])=={str(t) for t in TIMES if t<=b["last"]},"unpaid check")
        prev=head["error"]
        for t in TIMES:
            if t>b["last"]:
                break
            s=b["values"][str(t)]
            need(t==s["t"] and len(s["radii"])==2 and len(s["poly"])==1 and
                 all(type(v) is int for v in [*s["poly"],s["error"],*s["radii"]]) and
                 all(0<=v<Z for v in s["radii"]) and s["error"]>=prev and
                 len(s["state"])==64 and int(s["state"],16)>0,"endpoint")
            prev=s["error"]
            if t<=stop:
                need(s==base["values"][str(t)],"changed visible input")
