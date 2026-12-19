"""Regression checks for the NumPy-only intervention reader."""
import numpy as np
import pytest

from paper.wave10.review import paths as p


def test_summation_margin_is_strict_even_at_an_exact_tie():
    proposal=float(99*(2**24-3*502))
    zero=float(100*(2**24-502))
    x=np.array([0.,np.nextafter(proposal,0),proposal,np.nextafter(proposal,np.inf),zero])
    assert p.above_margin(x,zero).tolist()==[True,True,False,False,False]
    for a,b in ((-1,1),(1,0),(1,np.nan),(np.inf,1)):
        with pytest.raises(ValueError):
            p.above_margin(a,b)


def test_block_is_the_resampling_unit_and_invalidity_is_retained():
    r=np.arange(32.)[:,None]
    assert p.effect("z",r)==p.effect("z",np.repeat(r,256,axis=1))
    r[4,0]=np.nan
    item=p.effect("z",np.repeat(r,3,axis=1))
    assert item["missing"]==1 and item["invalid"]==3
    assert item["ci_low"] is item["mean"] is item["ci_high"] is None
    assert p.vote("z",np.ones(32,bool),4)["adjusted"]==4/2**32
    with pytest.raises(ValueError):
        p.vote("z",np.ones((32,256),bool),53)


def prefix_data():
    data={}
    for k in p.CUTS:
        x=np.zeros((32,256,4))
        x[...,0]=10 if k==0 else 9
        x[...,1]=100 if k==0 else (101 if k<=50 else 108)
        x[...,2]=501
        x[...,3]=float(k>0)
        data["cut_ks_"+str(k)]=x
    return data


def test_prefix_alarm_timing_and_denominator_fail_closed():
    d=prefix_data()
    full=d["cut_ks_500"]
    full[0,1,2]=50
    full[1,1,2]=51
    full[2,1,2]=251
    d["cut_ks_0"][3,2,1]=np.nan
    r=list(p.withdrawal(d,"ks"))
    assert [v["wins"] for v in r[:3]]==[28,30,29]
    assert all(v["missing"]==1 and v["mean"] is None for v in r[3:])
    d["cut_ks_250"][0,0,0]+=1
    with pytest.raises(ValueError,match="prefix"):
        list(p.withdrawal(d,"ks"))


def test_no_independent_majorities_for_all_paths_tied_or_exact_half():
    d=prefix_data()
    d["cut_ks_500"][:,:128,1]=100.
    assert next(p.withdrawal(d,"ks"))["wins"]==0
    d["cut_ks_500"][:,127,1]=101.
    assert next(p.withdrawal(d,"ks"))["wins"]==32


def test_signed_intersection_requires_matching_trajectories():
    d={}
    for k in (2,4):
        for s in ("zero","own_plus","own_minus"):
            x=np.full((32,256,8),-1.)
            x[...,:5]=100.
            if s!="zero":
                first=0 if k==2 else 13
                x[:,first:first+13,4]=92.
            d[f"sign_jets_{k}_{s}"]=x
    assert list(p.signed(d,"jets","own"))[-1]["wins"]==0
    for s in ("own_plus","own_minus"):
        d["sign_jets_4_"+s][:,:13,4]=92.
    d["sign_jets_4_zero"][5,0,5]=79
    assert list(p.signed(d,"jets","own"))[-1]["wins"]==31


def test_packets_preserve_raw_floats_and_canonical_headers(tmp_path):
    from scripts.wave10_review_storage import write_arrays,write_packet
    import zipfile
    source=tmp_path/"source"
    source.mkdir()
    arrays={"b":np.array([1.,np.nan,-0.],dtype="<f8"),"A":np.array([3],dtype="<i4")}
    path=source/"z.npz"
    write_arrays(path,arrays)
    x=path.read_bytes()
    write_arrays(path,dict(reversed(list(arrays.items()))))
    assert path.read_bytes()==x
    with np.load(path,allow_pickle=False) as d:
        for k,v in arrays.items():
            assert d[k].tobytes()==v.tobytes()
    (source/"README.md").write_bytes(b"test")
    packet=tmp_path/"test.zip"
    write_packet(source,packet)
    for f,entries in [(packet,["README.md","z.npz"]),(path,["A.npy","b.npy"])]:
        with zipfile.ZipFile(f) as z:
            assert z.namelist()==entries
            assert all(v.create_system==3 and v.date_time==(2000,1,1,0,0,0) for v in z.infolist())
    with pytest.raises(ValueError):
        write_arrays(tmp_path/"bad.npz",{"../array":np.zeros(1)})
