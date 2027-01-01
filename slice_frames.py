"""Slice the two plates in each generated torso kit locally, without printer I/O."""
import concurrent.futures
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile
from xml.etree import ElementTree

import trimesh
from inspect_gcode import inspect_file
from plate_tools import project

ROOT = Path(__file__).resolve().parent
ORCA = ROOT / "vendor/orca"
PROFILES = ORCA / "resources/profiles/Snapmaker"


def profile(kind,name):
    path = PROFILES/kind/(name+".json")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    parent = data.pop("inherits", None)
    return {**profile(kind,parent),**data} if parent else data


def settings(dest, support, label):
    machine = profile("machine","Snapmaker U1 (0.4 nozzle)")
    process = profile("process","0.20mm Standard @Snapmaker U1 (0.4 nozzle)")
    filament = profile("filament","Generic PLA @U1 0.4 nozzle")
    core = label == "core"
    process.update(curr_bed_type=machine["default_bed_type"],layer_height="0.2",
                   enable_prime_tower="0",wall_loops="5" if core else "3",
                   sparse_infill_density="45%" if core else "15%",
                   outer_wall_speed="50" if core else "30",print_sequence="by layer",
                   enable_support="0" if support=="none" else "1",
                   support_type="tree(auto)" if support=="tree" else "normal(auto)",
                   support_on_build_plate_only="1",brim_type="outer_only",brim_width="3")
    paths = []
    for item in (machine,process,filament):
        path = dest/(item["name"]+".json")
        path.write_text(json.dumps(item,indent=2))
        paths.append(str(path))
    return paths


def schedule(label,armored,height):
    # Plate-local Z after orientation. The pin bores, studs and socket
    # shoulders are the high-detail bands. Keep the U1 first layer.
    if label=="core":
        bands=[(0,.2),(3,.24),(4,.12),(9.6,.12),(10.5,.2),(11,.12),
               (18.6,.12),(19.6,.2),(height,.2)]
    else:
        socket=4.35 if armored else 3.05
        bands=[(0,.12),(1,.16),(socket-.6,.10),(socket+3,.10),
               (socket+4,.16),(height-.6,.12),(height,.10)]
    return ";".join(f"{z:.5f};{h}" for z,h in bands)


def slice_plate(folder,label,support,dest):
    dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(folder/(label+".3mf")) as archive:
        doc = ElementTree.fromstring(archive.read("3D/3dmodel.model"))
    parts = []
    for obj in doc.findall(".//{*}mesh"):
        vertices=[[float(v.get(k)) for k in "xyz"] for v in obj.findall(".//{*}vertex")]
        faces=[[int(f.get(k)) for k in ("v1","v2","v3")] for f in obj.findall(".//{*}triangle")]
        parts.append(trimesh.Trimesh(vertices, faces))
    mesh = trimesh.util.concatenate(parts)
    if len(mesh.split()) != (4 if label=="core" else 6):
        raise ValueError("Unexpected plate inventory")
    # A single multipart model ensures the same layer progression across
    # all islands. Keep the editable per-part 3MF alongside this input.
    model = dest/(label+"-adaptive.3mf")
    model.write_bytes(project([(label,1,mesh)]))
    heights = schedule(label,folder.name.endswith("-armored"),mesh.extents[2])
    with zipfile.ZipFile(model,"a") as archive:
        for prefix in ("","Slic3r_PE_"):
            archive.writestr(f"Metadata/{prefix}layer_heights_profile.txt","object_id=1|"+heights+"\n")
    machine,process,filament = settings(dest,support,label)
    args=[str(ORCA/"AppRun"),"--slice","0","--arrange","0","--load-settings",machine+";"+process,
          "--load-filaments",filament,"--outputdir",str(dest),str(model)]
    res=subprocess.run(args,capture_output=True,text=True,cwd=dest,timeout=300)
    log=res.stdout+res.stderr
    (dest/"slicer.log").write_text(log)
    if res.returncode:
        raise RuntimeError(log[-1200:])
    gcode=dest/"plate_1.gcode"
    check=inspect_file(gcode)
    data=gcode.read_text()
    fields=dict(re.findall(r"^; ([^=\n]+?) = (.*)$",data,re.M))
    layers=[float(x) for x in re.findall(r"^;Z:([.\d]+)",data,re.M)]
    steps=[round(b-a,3) for a,b in zip(layers,layers[1:])]
    core = label == "core"
    if (not check["extrusion_moves"] or not steps or min(steps)>(.14 if core else .11) or max(steps)<(.19 if core else .14)
        or max(steps)>(.25 if core else .165)
        or fields.get("wall_loops")!=("5" if core else "3")
        or fields.get("sparse_infill_density")!=("45%" if core else "15%")
        or fields.get("printer_model")!="Snapmaker U1" or fields.get("filament_type")!="PLA"
        or fields.get("curr_bed_type")!="Textured PEI Plate" or not fields.get("nozzle_diameter","").startswith("0.4")):
        raise ValueError((folder,label,fields.get("curr_bed_type"),sorted(set(steps))))
    metrics=dict(walls=int(fields["wall_loops"]),infill=fields["sparse_infill_density"],plate=label,support=support,first_layer=layers[0],layers=len(layers),
                 min_mm=min(steps),max_mm=max(steps),grams=float(fields["total filament used [g]"]),
                 time=fields["estimated printing time (normal mode)"],checks=check)
    (dest/"report.json").write_text(json.dumps(metrics,indent=2))
    return metrics


def main(folder):
    kits=json.loads((folder/"kits.json").read_text())
    if len(kits)!=16 or any(not re.fullmatch(r"[a-z-]+-(standard|armored)",name) for name in kits):
        raise ValueError("Expected 16 torso kits")
    output=Path(tempfile.mkdtemp(prefix="slices-",dir=folder))
    print(output,flush=True)
    def run(task):
        name,label=task
        result=slice_plate(folder/name,label,"normal" if label=="core" else "none",output/name/label)
        print(name,label,result["grams"],result["time"],flush=True)
        return {**result,"kit":name}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(run,[(name,label) for name in kits for label in ("core","panels")]))
    (output/"summary.json").write_text(json.dumps(rows,indent=2))
    guide = (ROOT/"README.md").read_text().split("### Torso frame prototype")[1].split("Run `make benchmark-viewer`")[0]
    with zipfile.ZipFile(output/"U1-torso-CAD.zip","w",zipfile.ZIP_DEFLATED) as cad:
        cad.writestr("README.txt",guide)
        cad.write(folder/"kits.json","kits.json")
        for name in kits:
            for path in sorted((folder/name).iterdir()):
                if path.is_file() and path.suffix in {".json",".stl",".step",".3mf",".py"}:
                    cad.write(path,path.relative_to(folder))
    with zipfile.ZipFile(output/"U1-torso-slices.zip","w",zipfile.ZIP_DEFLATED) as sliced:
        sliced.writestr("README.txt",guide)
        sliced.write(output/"summary.json","summary.json")
        for row in rows:
            plate=output/row["kit"]/row["plate"]
            for path in sorted(plate.iterdir()):
                if path.is_file():
                    sliced.write(path,path.relative_to(output))


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
