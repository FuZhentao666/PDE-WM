"""Build one anonymous, reproducible archive of offline empirical and theory checks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import audit
from scripts.wave10_review_storage import write_packet

SOURCE=ROOT/"paper/wave10/review"
IDENTIFIER=re.compile(rb"(?:github\.com|[A-Z]:[\\/](?:projects|Users)|/home/|/opt/ml/|"
                      rb"FuZhentao|bw-worker|bw-master|pde[-_]wm|wave[-_ ]?10|"
                      rb"@(?:[a-z0-9.-]+)\.(?:com|org|edu)|copyright|license)",re.I)


def clean_text(name,body):
    m=IDENTIFIER.search(body)
    audit.need(not m,f"Review attribution in {name}, matched {m and m.group()!r}")
    return body.decode("utf-8-sig").replace("\r\n","\n").encode()


def member(folder,name):
    data=folder/(name+"-audit.zip")
    with ZipFile(data) as z:
        audit.need(sorted(z.namelist())==sorted((*audit.PACKETS[name],"README.md")),"Wrong fields for "+name)
        for file in z.namelist():
            x=z.read(file)
            if file.endswith((".md",".py",".json",".csv")):
                clean_text(file,x)
            if file.endswith(".py"):
                audit.need(x==clean_text(file,(SOURCE/file).read_bytes()),"Stale "+file)
    return audit.digest(data)


def components(results,folder,partial):
    from scripts import build_wave10_review_packet as pri,build_wave10_path_packet as paths
    from scripts import check_wave10_rotation as rot
    archive=results/"wave10_archive"
    pri.pack(results,folder/"primary-audit.zip")
    paths.build(results,folder/"paths-audit.zip")
    fields=rot.arrays(archive/"shear")
    rot.compare(list(rot.ro.contrasts(fields)),archive/"shear")
    rot.packet(folder/"rotation-audit.zip",fields)
    if not partial:
        from scripts import build_wave10_precision_packet as refits
        from scripts import build_wave10_charge_packet as charges, build_wave10_field_packet as field
        from scripts import build_wave10_intervention_packet as intervention
        from scripts import build_wave10_distance_packet as distances
        from scripts import build_wave10_feedback_packet as feedback
        from scripts import build_wave10_native_packet as native
        from scripts import build_wave10_device_packet as devices
        from scripts import build_wave10_replay_packet as replay
        from scripts import build_wave10_seed_packet as seeds
        from scripts import check_wave10_multiplicity as tests
        refits.build(results,folder/"refits-audit.zip",with_width=True)
        charges.build(results,folder/"charges-audit.zip")
        field.build(results,folder/"field-audit.zip")
        intervention.build(results,folder/"interventions-audit.zip")
        distances.build(results,folder/"interventions-audit.zip",folder/"distances-audit.zip")
        feedback.build(results,folder/"feedback-audit.zip")
        native.build(results,folder/"native-audit.zip")
        devices.build(results,folder/"devices-audit.zip")
        replay.build(results,folder/"replay-audit.zip")
        seeds.build(results,folder/"seeds-audit.zip")
        with TemporaryDirectory() as tmp:
            tests.build(archive,Path(tmp),folder/"multiplicity-audit.zip")


def assemble(results,folder,partial):
    archive=results/"wave10_archive"
    for k in (audit.BASE if partial else audit.PACKETS):
        member(folder,k)
    for name in audit.STATIC:
        if name in audit.DERIVED:
            if name.endswith(".csv"):
                clean_text(name,(folder/name).read_bytes())
            continue
        if name.endswith(".csv") and not name.startswith("two_"):
            path=archive/("shear" if name=="orientation.csv" else "evidence")/name
        else:
            path=SOURCE/("AUDIT.md" if name=="README.md" else name)
        raw=clean_text(name,path.read_bytes())
        if partial and name=="README.md":
            # The partial build is an engineering check only. Remove unavailable entries.
            lines=raw.decode().splitlines()
            lines=[line for line in lines if not any(line.startswith("| "+p+" |")
                    for p in set(audit.PACKETS)-set(audit.BASE))]
            lines[0]="# Interim build for three empirical packets and theory"
            lines.insert(1,"\nThis partial build cannot certify the complete study. Its complete_run field stays false.")
            raw=("\n".join(lines)+"\n").encode()
        (folder/name).write_bytes(raw)
    files={p.name:audit.digest(p) for p in folder.iterdir()}
    body=dict(format=1,partial=partial,sha256=files)
    (folder/"manifest.json").write_bytes((json.dumps(body,indent=2,sort_keys=True)+"\n").encode())
    audit.inventory(folder)


def verify(package,partial):
    with TemporaryDirectory() as d:
        root=Path(d)
        src=root/"inputs"
        src.mkdir()
        with ZipFile(package) as z:
            names=(*audit.STATIC,"manifest.json",*(s+"-audit.zip" for s in
                                                      (audit.BASE if partial else audit.PACKETS)))
            audit.need(sorted(z.namelist())==sorted(names),"Supplement membership changed")
            for name in names:
                (src/name).write_bytes(z.read(name))
        subprocess.run([sys.executable,"-I","-B",src/"audit.py","--out",root/"checked"],cwd=root,check=True)
        report=json.loads((root/"checked/verified.json").read_bytes())
        audit.need(report["complete_run"] is (not partial) and report["partial"] is partial and
                   report["linked_votes"]==(None if partial else 6112) and
                   report["paired_device_votes"]==(None if partial else 480) and
                   report["paired_stream_votes"]==(None if partial else 1728) and
                   set(report["checks"])==set((*audit.inventory(src),*audit.EXTRA,*audit.NUMERIC)),
                   "Unexpected check coverage")


def build(results,out,partial=False,existing=None):
    out=out.resolve()
    if partial:
        audit.need(out.name.endswith("-partial.zip"),"Use a -partial.zip destination for an interim build")
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as d:
        root=Path(d)
        folder=root/"inputs"
        folder.mkdir()
        if existing:
            for k in (audit.BASE if partial else audit.PACKETS):
                name=k+"-audit.zip"
                shutil.copyfile(existing/name,folder/name)
        else:
            components(results,folder,partial)
        if existing and all((existing/name).is_file() for name in audit.DERIVED):
            for name in audit.DERIVED:
                shutil.copyfile(existing/name,folder/name)
        else:
            from scripts.build_wave10_ballots import build as pack_ballots
            pack_ballots(results,folder)
        assemble(results,folder,partial)
        temp=root/"packed.zip"
        write_packet(folder,temp)
        verify(temp,partial)
        temp.replace(out)
    print(out.name,out.stat().st_size,audit.digest(out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path)
    p.add_argument("--partial",action="store_true",help="Only the three earlier ledgers and theory for preflight")
    p.add_argument("--existing",type=Path,help="Use previously built packet files instead of regenerating them")
    a=p.parse_args()
    name="supplement-partial.zip" if a.partial else "supplement.zip"
    build(a.results,a.out or ROOT/"output/review"/name,a.partial,a.existing)
