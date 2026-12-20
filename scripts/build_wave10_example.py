"""Create a CPU example of the native internal protocol with new, unassigned data."""
from __future__ import annotations

import argparse
import ast
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.build_wave10_supplement import clean_text,SOURCE
from scripts.wave10_review_storage import write_packet

# Normalized LF digests checked against 075900e8ea3c4344addde153d12f7dbb782c9d19.
PINNED={
    "pde_wm/envs/spectral_control_envs.py": "b64401e0e4ede5aa45295e1b186cd241f75538b464995f5c2912984479fb4b3d",
    "scripts/generate_datasets.py": "0c544048d71463d1cf6b750e84c69a72c96dfe2d78c964313370a4a189235c1b",
    "scripts/run_wave9_long_closed_loop.py": "4cc373deeb6fa473392075d8ae306478a02beabfee10e94ce64f8b8332608ad3",
    "pde_wm/models/route_b_ph_wm.py": "3248db2633f47271a027d4fd0a8c160dec7bc78a8acb714745695d27077ddef1",
    "pde_wm/wave10/bank.py": "0d136903e1cb6562f21f07e10a2f589a2ee4ca8808a23f1959257ead0c8abeeb",
    "pde_wm/wave10/physical.py": "407947d1f7599a338dd2b95158d97dd1955574b61a65ffcc008f8697f69167ff",
    "pde_wm/wave10/teaching.py": "92188bf89dcfe49afcc11bd1856b99a97a79038c1041917585794669c8c1b3cb",
    "pde_wm/wave10/observer.py": "3855d80ca985114e8d43a039144edbda71a446eb2eaa2c80e71a8da6e6a6b6a5",
    "pde_wm/wave10/fir.py": "72dfe0b42a48ad28b781633e67a9d29cc1b8cf08f875d89d01041e6b399a6e16",
    "pde_wm/wave10/work.py": "2c768a3ae76702bd92a73258f0e396fe538975532b3acee94d9eb1fbd3845c6c",
    "pde_wm/wave10/telemetry.py": "185ad58c0c821731126941fadb712104ca6b1b665dbcd96a566685d2e1939974",
    "pde_wm/wave10/panel.py": "5ad7f75f2fdc4e08fe3a613f6e8efa683580206a3c57ba2db5330a04ded25a5f",
    "pde_wm/wave10/common.py": "68b112148ef4dc24a1a404425a80841ca1f67a82af3fcb0a200638ac2f7e72f8"
}


def text_of(file):
    data=(ROOT/file).read_bytes().replace(b"\r\n",b"\n")
    if sha256(data).hexdigest()!=PINNED[file]:
        raise ValueError("The pinned component changed: "+file)
    return data.decode("utf8")


def between(source,start,stop=None):
    if source.count(start)!=1:
        raise ValueError("Ambiguous marker "+start)
    i=source.index(start)
    end=source.index(stop,i+len(start)) if stop else len(source)
    return source[i:end].rstrip()


def select(source,*names):
    """Pull named definitions with their decorators and original inline comments."""
    rows=source.splitlines()
    items={x.name:x for x in ast.parse(source).body if isinstance(x,(ast.FunctionDef,ast.ClassDef))}
    parts=[]
    for name in names:
        line=items[name]
        number=min(d.lineno for d in [line,*line.decorator_list])
        parts.append("\n".join(rows[number-1:line.end_lineno]))
    return "\n\n\n".join(parts)


def render():
    code={Path(f).stem:text_of(f) for f in PINNED}
    teacher=code["teaching"]
    observer=code["observer"]
    panel=code["panel"]
    # Same deployment loop with the single registered history law. Exclude
    # other privileged labels and projection branches from this example.
    loop=between(panel,'    init = bank["initial"]','    cpu_zero = bank[')
    loop=loop.replace('            law = arms[i][3]\n','')
    loop=loop.replace("feedback(reading, law, operators) if law in PROJECTIONS else ","")
    remove=between(loop,'        if operators is not None:', '        error = ')
    loop=loop.replace(remove+"\n","")
    teacher_loop=between(teacher,"    linear = torch.cat([basis/len(basis), proj]",'    meta_out = dict(')
    remove=between(teacher_loop,"        if additional:","        q = energy(u)")
    teacher_loop=teacher_loop.replace(remove+"\n","")
    blocks={
        "PLANTS":between(code["spectral_control_envs"],"class BaseSpectralPDEEnv"),
        "EPISODES":select(code["generate_datasets"],"_sample_exploratory_actions",
                          "_step_with_forcing","collect_trajectories","collect_rademacher_perturbations"),
        "DRAW":select(code["run_wave9_long_closed_loop"],"_sample_forcing_and_noise"),
        "POD":between(code["route_b_ph_wm"],'        n_tr, t_len = int(u_train.shape[0]),',
                      '        z_tr = (u_tr @ d_basis)'),
        "HELPERS":select(code["common"],"tensor_id","hashes","ident")+"\n\n\n"+
                  select(code["bank"],"finite","energy","effort","f_at","step")+"\n\n\n"+
                  select(code["physical"],"actuator","maps")+"\n\n\n"+
                  select(teacher,"layout","_streams"),
        "TEACH":teacher_loop,
        "MODELS":select(observer,"Observer","Causal","losses"),
        "FIT":between(observer,'    valid = data["valid"]\n    for field in','    checkpoint = dest.'),
        "UPDATES":between(observer,'    for t in range(start, updates):','        if (t+1) % 200 == 0'),
        "LINEAR":between(code["fir"],"TAPS = 8","def _protocol("),
        "WORK":select(code["work"],"WorkAudit"),
        "TELEMETRY":between(code["telemetry"],"MODULES = (","class Spectrum:"),
        "EVO":select(panel,"advance"),
        "LOOP":loop,
        "EQUATIONS":between((ROOT/"pde_wm/wave10_policy_audit.py").read_text(encoding="utf8"),"LIMITS = (6,"),
        "PLANT_REPLAY":('PANEL_FIELDS = ("field", "effort", "cost", "cumulative", "physical_flag")\n\n\n' +
                         select((ROOT/"scripts/replay_wave10_actuation.py").read_text(encoding="utf8"),
                                "incoming_noise","comparison","play").replace(
                         "    from pde_wm.wave10_policy_audit import identical_class\n","").replace(
                         "    from pde_wm.wave10_policy_audit import sample\n",""))
    }
    src=(SOURCE/"simulation.py.in").read_text(encoding="utf-8")
    for k,v in blocks.items():
        tag="# @"+k+"@"
        if src.count(tag)!=1:
            raise ValueError("Absent or repeated block "+k)
        src=src.replace(tag,v)
    if "# @" in src:
        raise ValueError("Unfilled placeholder")
    code=clean_text("example.py",src.encode())
    compile(code,"example.py","exec")
    return code


PULSE_PINS = {
    "veto":"024e061d5d2a3cba0cb682d02743c0b5442074a7a7f7fd7c91f55ab8ae3cee08",
    "charge":"046f01d77feb036c620cf886e94181bc1c8cc9a5f8dccc638af5478fa44b7023",
    "margin":"bb4096bba81041794d0043cf8592516ed6333cf912edb5e8c62848f09b9ccba0",
    "galerkin":"5a2751b900fdc3a43eb34351885ed46b2880381e13805db238b96d423decaf1b",
}


def pulse_sources():
    """Ship the actual solver and decision kernels, excluding file and cluster drivers."""
    raw = {}
    for key,h in PULSE_PINS.items():
        p = ROOT/"pde_wm"/("wave10_"+key+".py")
        body = p.read_bytes().replace(b"\r\n",b"\n")
        if sha256(body).hexdigest()!=h:
            raise ValueError("Changed pulse component "+key)
        raw[key]=body.decode()
    shared = ("from __future__ import annotations\n\nimport time\nimport torch\n"
              "import galerkin as spectral\nfrom galerkin import require\n"
              "from example import hashes, ident, list_finite, tensor_id\n")
    first = raw["veto"]
    veto = (shared+"from example import build_env, layout, maps, _sample_forcing_and_noise\n\n"
            +select(text_of("pde_wm/wave10/common.py"), "environment")+"\n\n\n"
            +"SOURCES=tuple((511013+137*j,601+2*j) for j in range(32))\n"
            +between(first,"N, H = 64, 500","def controllers(")+"\n\n\n"
            +between(first,"def squared(","def run("))
    margin = (shared+"import veto as source\n\n"+
              between(raw["margin"],"N,H=16,500","def run("))
    charge = (shared+"import veto as source\nimport margin as ray\n\n"+
              between(raw["charge"],"N, H, ENDS, SCALES","def run("))
    outputs = {}
    for name,text in (("galerkin",raw["galerkin"]),("veto",veto),("margin",margin),
                      ("charge",charge),("pulses",(SOURCE/"pulses.py.in").read_text(encoding="utf8"))):
        if name in ("veto","margin","charge"):
            line = "    from pde_wm.wave10.telemetry import list_finite\n"
            if text.count(line)!=1:
                raise ValueError("Wrong telemetry import in "+name)
            text=text.replace(line,"")
        file=name+".py"
        outputs[file]=clean_text(file,(text.rstrip()+"\n").encode())
        compile(outputs[file],file,"exec")
    return outputs


def sources():
    program=clean_text("from_seed.py",(SOURCE/"from_seed.py.in").read_bytes())
    compile(program,"from_seed.py","exec")
    return {"example.py":render(),"from_seed.py":program,**pulse_sources(),
            "README.md":clean_text("README.md",(SOURCE/"SIMULATION.md").read_bytes())}


def build(dest,check=False):
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as d:
        root=Path(d)
        folder=root/"example"
        folder.mkdir()
        files=sources()
        for name,body in files.items():
            (folder/name).write_bytes(body)
        z=root/"example.zip"
        write_packet(folder,z)
        with ZipFile(z) as f:
            if sorted(f.namelist())!=sorted(files) or any(f.read(k)!=v for k,v in files.items()):
                raise ValueError("Archive changed")
        if check:
            for env in ("ks","jets","turb"):
                subprocess.run([sys.executable,"-I","-B",folder/"example.py","--plant",env,"--out",root/env,"--replay"],
                               cwd=root,check=True)
            subprocess.run([sys.executable,"-I","-B",folder/"pulses.py","--plant","jets","--panels",
                            "veto","margin","charge","--out",root/"actions"],cwd=root,check=True)
        z.replace(dest)
    print(dest.name,dest.stat().st_size,sha256(dest.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"output/review/example.zip")
    p.add_argument("--check",action="store_true",help="Also run the three small primary demonstrations and a Jets intervention check")
    a=p.parse_args()
    build(a.out.resolve(),a.check)
